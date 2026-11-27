# 真实数据集评估协议 — 两种范式详解

## 核心问题

在 MovieLens / Yelp 上评估 bandit 算法时，有一个根本性的矛盾：

> **SVD 分解需要数据，但你不能在评估时 oracle 地看到这些数据。**

这导致了两种截然不同的评估范式，它们各有优劣，论文中应该明确说明用的是哪一种。

---

## 范式 A：合成 θ* 评估（SVD 分解 + 线性奖励）

### 核心思想

用 SVD 分解出 user 和 item 的 latent 特征，把它们当作"真实的"偏好参数 θ*，然后用线性模型 `reward = item^T · θ*_user + noise` 来生成奖励。

### 数据划分（关键：两批用户）

```
全部用户 U  ──划分──→  U_train (第一批)  |  U_eval (第二批)
全部物品 I  ──────→   I (共用，不划分)

Step 1: 用 U_train × I 的交互数据做 SVD
  R_train[u, i] = rating   (只有第一批用户的评分)
  U_svd, S, V_svd^T = SVD(R_train)

  → item_features = V_svd[:, :d] * S[:d]     # 从第一批用户的数据中学到
  → θ*_train_users = U_svd[:, :d] * S[:d]    # 第一批用户的 latent θ*

Step 2: 为第二批用户估计 θ*
  方法 1: Ridge regression
    对每个 u ∈ U_eval，用 u 的少量评分和已知的 item_features:
    θ*_u = (X^T X + λI)^{-1} X^T y
    其中 X = item_features[u 评过的 items], y = u 的评分

  方法 2: 折叠投影 (fold-in)
    θ*_u = (V_svd^T)^{-1} · r_u   (用户评分向量投影到 latent 空间)

Step 3: 在第二批用户上做 bandit 评估
  for each round:
    user = sample from U_eval
    arms = sample 25 items from I → 给 agent 看 item_features
    agent 选一个 arm
    reward = item_features[chosen]^T · θ*_user + noise
    opt_reward = max over 25 arms of (item_features^T · θ*_user)
```

### 为什么要分两批用户？

```
如果 SVD 和评估用同一批用户:
  SVD 已经"看到了"这些用户的偏好
  → item_features 里编码了这些用户的共现模式
  → 信息泄漏：agent 通过 item_features 间接知道了 θ*

正确做法:
  SVD 只用第一批用户的数据 → 学到的是"物品的通用特征"
  第二批用户对 SVD 来说是完全未知的
  → 没有信息泄漏
  → 更接近真实场景：推荐系统面对新用户
```

### 优点

- **有 oracle θ\***：可以计算精确的 opt_reward 和 cumulative_regret
- **可控噪声**：可以调节 noise_std，做灵敏度分析
- **与理论一致**：和 bandit 论文的理论假设（线性奖励）完全匹配

### 缺点

- **θ\* 是近似的**：SVD 分解不是用户的真实偏好，只是低秩近似
- **线性假设可能不成立**：真实用户偏好可能是非线性的
- **需要足够多的第一批用户**：SVD 质量取决于训练数据量

### 代码实现

```python
from bandit_lib.data.pipeline import DataPipeline

# Step 1: 加载并划分用户
pipe = DataPipeline("movielens_csv",
                    ratings_path="ratings.csv",
                    movies_path="movies.csv")
pipe.add_transform("binarize", threshold=4.0)
pipe.add_transform("subsample_users", n_users=2000)  # 取活跃用户
pipe.add_transform("decompose_train_test",
                    method="svd",        # 或 "als"
                    target_dim=10,
                    train_ratio=0.8,     # 80% 用户用于 SVD
                    add_bias=True)
bundle = pipe.run()

# bundle.meta["train_mask"] 标记了哪些交互属于训练集
# user_features 和 item_features 都来自同一个 SVD（同一个 latent space）

# Step 2: 用 RealDataEnv 评估（默认使用点积作为奖励模型）
from bandit_lib.envs.real_data import RealDataEnv
env = RealDataEnv(data=bundle, n_arms=25, noise_std=0.1)
```

---

## 范式 B：真实奖励评估（Replay / 直接查表）

### 核心思想

不构造 θ*，直接用用户的**真实评分**作为 reward。agent 选中 item 后，查交互日志里该 (user, item) 对的真实评分。

### 数据处理

```
全部交互 ──→ 交互日志 {(user, item, rating)}

每轮:
  user = 随机到达
  arms = 采样 25 个 item
  agent 选一个 arm
  
  如果 (user, chosen_item) 在日志里有记录:
    reward = 真实评分 (例如 4.5 分)
  否则:
    reward = item_feature^T · user_feature  (点积 fallback)

  opt_reward = max(所有 25 个 arm 的奖励)
    问题: 这个 "opt" 也可能有 fallback 的，不是真正的 oracle
```

### 关键问题：没有真正的 θ*

```
范式 A: opt_reward = max(item^T · θ*_user)  ← θ* 是已知的
范式 B: opt_reward = max(查表或点积估计)     ← 这不是真正的 oracle

后果:
  1. cumulative_regret 的含义变了
     范式 A: regret = "与全知 oracle 的差距"（理论意义明确）
     范式 B: regret = "与当轮最好 arm 的差距"（经验意义，有噪声）

  2. 如果 25 个 arm 里有些 (user, item) 对没有真实评分
     → opt_reward 可能来自点积估计，不完全可靠
```

### 优点

- **最真实**：直接使用用户实际评分，不依赖任何模型假设
- **无线性假设**：不假设 reward = item^T · θ*
- **实现简单**：不需要 SVD 分解

### 缺点

- **没有真正的 oracle**：regret 的理论意义弱
- **稀疏性问题**：大量 (user, item) 对没有评分，必须 fallback
- **fallback 引入偏差**：点积估计可能不准

### 代码实现

```python
# 直接加载 LOCB 预处理的 .npy（特征已经提取好）
from bandit_lib.data.loaders import load_movielens_npy
bundle = load_movielens_npy("path/to/LOCB/")

# RealDataEnv 默认行为：
#   有交互日志 → 查表
#   没有 → 点积 fallback
from bandit_lib.envs.real_data import RealDataEnv
env = RealDataEnv(data=bundle, n_arms=25, noise_std=0.0)
```

---

## 两种范式的对比

```
                    范式 A                      范式 B
                    (合成 θ* 评估)              (真实奖励评估)

数据划分            两批用户 + 共用 item        不需要划分
                    (第一批做 SVD，第二批评估)

特征来源            SVD(R_train)               LOCB 预处理 .npy
                    只用第一批用户的数据         全量数据（有泄漏风险）

奖励计算            item^T · θ*_user + noise    查表（真实评分）
                                                缺失时点积 fallback

oracle (θ*)         有，SVD 给出的 θ*           没有，只有每轮的经验最优

regret 含义         与全知 oracle 的差距         与当轮最好 arm 的差距
                    （理论意义强）               （经验意义）

线性假设            假设成立                     不假设

信息泄漏            无（两批用户隔离）           有（LOCB 全量 SVD）
                    如果用 decompose_train_test

适用场景            理论验证、regret bound 对比  实际推荐效果评估

论文中怎么说        "线性模型下的 regret 对比"  "在真实交互数据上的评估"
```

---

## 推荐做法

### 论文中同时报告两种范式

```
Table 1: Cumulative regret on synthetic θ* (范式 A)
  - 展示算法在线性假设下的 regret 表现
  - 可以和理论 O(√T) bound 对比
  - 用 decompose_train_test 避免信息泄漏

Table 2: Cumulative reward on real interactions (范式 B)
  - 展示算法在真实推荐场景的效果
  - 用 CTR / HitRate 作为主要指标（不依赖 oracle）
  - 明确标注 "regret 基于经验最优，非 oracle"
```

### 数据划分方案

```
范式 A:
  MovieLens-25M: 2000 users (train) + 500 users (eval) × 10000 items
  Yelp:          同上
  SVD 维度:      d=10, add_bias=True (LOCB 惯例)

范式 B:
  直接使用 LOCB .npy
  所有 2000 users × 10000 items
  标注: "features extracted by SVD on full data (LOCB protocol)"
```

---

## 实现细节

### 范式 A 的 RealDataEnv 行为

```python
# envs/real_data.py 的 step() 方法

# 计算所有 25 个 arm 的奖励:
if self._reward_lookup:
    # 有交互记录 → 用真实评分
    all_r[a] = self._reward_lookup[(uid, item_id)]
else:
    # 无记录 → 用点积 (这就是 θ*^T · x)
    all_r[a] = item_features[a] @ user_features[uid]

# 范式 A 中:
#   user_features 来自 SVD → 就是 θ*
#   item_features 来自 SVD → 就是 arm 特征
#   点积 = θ*^T · x → 就是线性奖励模型
#   所以"fallback"反而是更纯粹的线性评估
```

### 范式 B 的稀疏性处理

```
MovieLens-25M:
  2000 users × 10000 items = 20,000,000 对
  实际有评分的:             约 500,000 对
  稀疏度:                   97.5%

每轮采样 25 个 arm:
  有评分的概率:   25 × (500000/20000000) ≈ 0.625 个
  → 平均只有不到 1 个 arm 有真实评分
  → 大部分奖励来自点积 fallback

Yelp 更稀疏，fallback 比例更高
```

这意味着范式 B 在稀疏数据集上其实**大部分奖励也是点积模型给出的**，和范式 A 的区别没有看起来那么大。但范式 A 的好处是 θ* 的可靠性有保证（因为只用训练集做 SVD），而范式 B 的点积 fallback 用了全量 SVD 的特征（有泄漏）。

---

## 预处理缓存机制

### 为什么需要预处理？

每次评估都从 LOCB 原始 .npy (2000×10000) 中筛选活跃用户/热门物品、
做 SVD、划分 train/test，很慢且结果不稳定（不同的随机种子筛出不同子集）。

解决方案：**一次预处理，多次采样。**

### 预处理流程

```
scripts/prepare_benchmark_data.py --data-dir /path/to/LOCB --sizes 5000 10000

执行过程:
  LOCB 原始 .npy (2000 users × 10000 items)
        │
        ├──→ 筛选最活跃的 5000 users × 最热的 5000 items
        │     ├── interactions.npy       # 该子集的交互记录
        │     ├── user_features.npy      # 原始 LOCB 特征 (范式 B 用)
        │     ├── item_features.npy
        │     ├── svd_user_features.npy  # SVD θ* (范式 A 用, 只用 train split)
        │     ├── svd_item_features.npy
        │     ├── train_mask.npy         # 哪些交互用于 SVD (80%)
        │     └── meta.json              # 所有参数记录
        │
        └──→ 筛选 10000 users × 10000 items
              └── (同上结构)
```

### 生成的目录结构

```
data/processed/
├── movielens_5000x5000/
│   ├── user_features.npy        (5000, 原始dim)    范式 B
│   ├── item_features.npy        (5000, 原始dim)    范式 B
│   ├── svd_user_features.npy    (5000, 11)         范式 A (10维+bias)
│   ├── svd_item_features.npy    (5000, 11)         范式 A
│   ├── interactions.npy         (N, 3)
│   ├── train_mask.npy           (N,) bool
│   └── meta.json
├── movielens_2000x10000/        # 原始规格（如果 n_users < size）
├── yelp_5000x5000/
└── yelp_2000x10000/
```

### 评估时直接加载（不再筛选）

```python
from bandit_lib.data.loaders import load_preprocessed

# 范式 B: 真实评分
bundle = load_preprocessed("data/processed/movielens_5000x5000", mode="lookup")

# 范式 A: SVD θ*
bundle = load_preprocessed("data/processed/movielens_5000x5000", mode="linear")
# 此时 bundle.user_features 就是 SVD θ*，item^T · user 是线性奖励
```

### 更小的样本量：从预处理结果中采样

如果需要 1000×1000 的实验（更快），不需要重新从原始数据筛选，
直接从 5000×5000 中随机采样：

```python
import numpy as np
from bandit_lib.data.loaders import load_preprocessed

bundle = load_preprocessed("data/processed/movielens_5000x5000", mode="linear")

# 随机采样 1000 个用户
rng = np.random.RandomState(42)
user_idx = rng.choice(bundle.n_users, 1000, replace=False)
item_idx = rng.choice(bundle.n_items, 1000, replace=False)

# 构建子集
from bandit_lib.data.loaders import DataBundle
sub = DataBundle(
    user_features=bundle.user_features[user_idx],
    item_features=bundle.item_features[item_idx],
    interactions=...,  # 需要过滤和 remap
    name="movielens_1000x1000",
)
```

这样从 5000×5000 采样出 1000×1000 / 2000×2000 / 3000×3000 等各种规格，
**特征空间完全一致**（都来自同一个 SVD），只是用户/物品子集不同。

### SVD 的 train/test 保证

```
5000×5000 预处理时:
  全部交互 ──80%──→ train_interactions ──SVD──→ θ* 和 item_features
              20%──→ test_interactions  (未参与 SVD)

评估时:
  范式 A: reward = item^T · θ*   ← θ* 来自 train split，无泄漏
  范式 B: reward = 查表(真实评分)  ← 交互包含 train+test，但 agent 看不到评分

meta.json 记录了:
  "train_ratio": 0.8
  "n_train": 4000 (示例)
  "binarize_threshold": 4.0
  "seed": 42             ← 保证可复现
```

---

## Lookup 模式的 arm 采样策略

稀疏数据集（Yelp 0.7%）的核心问题：如果从全部 item 中随机采 10 个 arm，
几乎不可能采到该用户有评分的——reward 全部来自点积 fallback，跟范式 A 没区别。

**解决方案（已实现）**：lookup 模式下，只从该用户有真实评分的 item 里采样 arm。

```
RealDataEnv (reward_mode="lookup"):
  每轮:
    user 到达
    pool = _user_items[user_id]   # 该用户评过的所有 item
    if len(pool) >= n_arms:
        arms = random.choice(pool, n_arms)   # 全部有真实评分
    else:
        arms = pool + random_padding          # 不够时用随机 item 补齐

RealDataEnv (reward_mode="linear"):
  每轮:
    arms = random.choice(all_items, n_arms)   # 从全部 item 采样
    reward = item^T · θ*_user                 # 点积，不需要查表
```

---

## SVD 特征：无 bias 列

SVD 分解 `R = UΣV^T` 后取 `UΣ[:,:d]` 和 `VΣ[:,:d]` 作为特征。
不再拼接 `1/√2` 常数列（LOCB/EE-Net 的工程 trick）。

原因：SVD 的第一个奇异向量已经捕获了全局偏置（某些物品普遍评分高），
额外的常数列数学上不必要，且会让 `--dim 10` 变成实际 11 维，容易混淆。

---

## 可配置参数

| 参数 | CLI flag | 默认值 | 说明 |
|------|----------|--------|------|
| arm 数量 | `--n-arms` | 10 | 每轮候选 item 数 |
| 特征维度 | `--dim` | 0 (=原始) | SVD 前 d 维 (截断) |
| 奖励模式 | `--reward-mode` | lookup | lookup / linear |
| 步数 | `--steps` | 5000 | bandit 交互轮数 |
| 种子数 | `--runs` | 5 | 统计显著性 |

---

## 总结

| 你在做什么 | 用哪个范式 | 命令示例 |
|-----------|-----------|---------|
| 和理论 bound 对比 | 范式 A | `benchmark --reward-mode linear --dim 10 --n-arms 10` |
| 展示真实推荐效果 | 范式 B | `benchmark --reward-mode lookup --n-arms 10` |
| 论文投稿 | 两个都报 | 同一个预处理目录，切换 `--reward-mode` |
| 快速调试 | 范式 B + 小样本 | `benchmark --data-dir .../sample0 --steps 500` |
| 严谨公平对比 | 范式 A + Docker | `benchmark --reward-mode linear` (默认走 Docker) |
