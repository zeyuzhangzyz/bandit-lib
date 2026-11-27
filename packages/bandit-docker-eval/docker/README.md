# Docker 评估系统 — 架构文档与代码走读

## 目录

- [评估模式：Docker vs Local](#评估模式docker-vs-local)
- [系统架构总览](#系统架构总览)
- [文件清单与职责](#文件清单与职责)
- [数据流：一次评估是怎么跑的](#数据流一次评估是怎么跑的)
- [核心类和函数详解](#核心类和函数详解)
- [7 个评估维度的 Tracker 详解](#7-个评估维度的-tracker-详解)
- [JSON 输出格式](#json-输出格式)
- [Docker 容器化细节](#docker-容器化细节)
- [常见调用方式](#常见调用方式)

---

## 评估模式：Docker vs Local

本系统提供两种评估模式。**论文中引用的结果必须来自 Docker 模式。**

| | Docker 模式 (默认) | Local 模式 (`--local`) |
|---|---|---|
| **用途** | 正式评估、论文报告、算法对比 | 开发调试、快速迭代、CI 测试 |
| **公平性** | CPU/内存限制、单线程、隔离容器 | 无隔离，受宿主机负载影响 |
| **可复现** | 固定 Python 3.11 + 固定依赖 | 取决于本地环境 |
| **速度** | 较慢（容器启动开销） | 快（直接 in-process） |
| **论文可引用** | **可以** | **不可以**（仅供参考） |
| **命令** | `bandit-lib benchmark ...` | `bandit-lib benchmark --local ...` |

### 设计原则

```
                    ┌──────────────────────┐
                    │  bandit-lib benchmark │
                    └──────────┬───────────┘
                               │
                    Docker 可用？
                     ╱          ╲
                   是             否
                  ╱                ╲
        ┌────────┴────────┐  ┌─────┴──────┐
        │  Docker 模式     │  │  Local 模式 │
        │  (自动构建镜像)   │  │  (自动降级)  │
        │  → 正式结果 ✓    │  │  → 开发用 △  │
        └─────────────────┘  └────────────┘
```

- **正式评估 → Docker**：报告 JSON 中 `meta.platform` 字段记录了容器环境信息，可追溯
- **开发调试 → Local**：修改代码后立即看结果，无需重建镜像
- **CI 测试 → Local**：GitHub Actions 中跑 `--local` 做 smoke test（不追求公平计时）

### 结果引用规范

在论文或报告中引用实验结果时：

```
实验在 Docker 容器中执行（bandit-eval:latest, Python 3.11,
--cpus 2, --memory 4g, OMP_NUM_THREADS=1），每个算法独立
容器运行，5 个随机种子取均值和标准差。
```

Local 模式的结果只能标注为 "preliminary" 或 "development results"。

---

## 系统架构总览

```
用户调用
  │
  ├── Python API:  DockerBenchmark(...).run_local()
  ├── CLI:         bandit-lib docker-eval --local ...
  └── Docker:      docker compose run --rm eval-movielens
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  docker_runner.py (宿主机侧)                                │
│  DockerBenchmark 类                                         │
│    ├── run()       → 启动 Docker 容器                       │
│    └── run_local() → 直接调用 _local_eval.py                │
└────────────┬────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────┐
│  _local_eval.py  (或容器内 entrypoint.py)                    │
│  run_evaluation()                                            │
│    │                                                         │
│    │  for each agent:                                        │
│    │    for each seed:                                       │
│    │      ┌─────────────────────────────────────────────┐   │
│    │      │  _run_single()                               │   │
│    │      │    1. _load_dataset() → DataBundle            │   │
│    │      │    2. 创建 Environment (Clustering/RealData)  │   │
│    │      │    3. 创建 Agent (from AGENT_TABLE)           │   │
│    │      │    4. 创建 Trackers:                          │   │
│    │      │       - RegretTracker (核心)                   │   │
│    │      │       - RewardTracker (核心)                   │   │
│    │      │       - TimeTracker (核心)                     │   │
│    │      │       - RankingTracker (perspectives)          │   │
│    │      │       - DiversityTracker (perspectives)        │   │
│    │      │       - FairnessTracker (perspectives)         │   │
│    │      │       - ColdStartTracker (perspectives)        │   │
│    │      │       - NormalizedRegretTracker (perspectives)  │   │
│    │      │    5. Evaluator(env, agent, trackers).run()    │   │
│    │      │    6. compute_perspectives(raw_metrics)        │   │
│    │      └─────────────────────────────────────────────┘   │
│    │                                                         │
│    │  _aggregate(runs, perspectives, n_steps)                │
│    │  _rankings(results, perspectives)                       │
│    │                                                         │
│    └── return { meta, results, rankings }                    │
└─────────────────────────────────────────────────────────────┘
```

### Evaluator 内部循环 (evaluator.py)

```
env.reset() → context
for t = 1 to n_steps:
    action = agent.select_arm(context)
    step_result = env.step(action)
    agent.update(context, action, reward)

    for tracker in trackers:
        tracker.on_step(t, context, action, step_result)
            │
            ├── RegretTracker:   记录 opt_reward - reward
            ├── RewardTracker:   记录 reward
            ├── TimeTracker:     (不做事，最后由 Evaluator 设置)
            ├── RankingTracker:  记录 hit/miss, CTR, NDCG
            ├── DiversityTracker: 记录 arm 选择计数 + ILD
            ├── FairnessTracker:  记录 per-user reward + per-arm 曝光
            ├── ColdStartTracker: 记录前 K 步 + 收敛检测
            └── NormalizedRegretTracker: 记录 NRR

    context = env.get_context()  (下一轮)

return { tracker.name: tracker.get_results() for tracker in trackers }
```

---

## 文件清单与职责

```
                                       调用关系
                                       ========

docker_runner.py ──run_local()──→ _local_eval.py ──→ evaluator.py
       │                               │                   │
       │                               │                   ▼
       │                               │            perspectives.py
       │                               │            (Tracker 类)
       │                               ▼
       │                          data/loaders.py  (加载数据)
       │                          envs/*.py        (创建环境)
       │                          agents/*.py      (创建 agent)
       │
       └──run()──→ docker/entrypoint.py (容器内，逻辑同上)
                   docker/Dockerfile
                   docker/docker-compose.yml
```

### 每个文件详细说明

| 文件 | 行数 | 角色 | 核心函数/类 |
|------|------|------|-----------|
| **`src/bandit_lib/evaluation/docker_runner.py`** | 431 | **宿主机编排器** | `DockerBenchmark` 类 |
| `src/bandit_lib/evaluation/_local_eval.py` | 237 | **本地执行引擎** | `run_evaluation()`, `_run_single()`, `_aggregate()`, `_rankings()` |
| `src/bandit_lib/evaluation/evaluator.py` | 153 | **核心评估循环** | `Evaluator.run()` — 驱动 agent-env 交互 |
| **`src/bandit_lib/evaluation/perspectives.py`** | 800 | **指标定义** | 6 个 Tracker 类 + `compute_perspectives()` + `create_perspective_trackers()` |
| `docker/entrypoint.py` | 536 | **容器内入口** | 同 `_local_eval.py`，但带 CLI argparse |
| `docker/Dockerfile` | 30 | **镜像定义** | 3 阶段：builder → runtime → gpu |
| `docker/docker-compose.yml` | 120 | **编排配置** | 4 个预配置服务 |
| `configs/docker_benchmark.yaml` | 173 | **基准配置** | benchmark groups: quick/full/fairness |

---

## 数据流：一次评估是怎么跑的

以 `DockerBenchmark(datasets=["synthetic"], agents=["linucb", "club"], n_steps=2000, n_runs=3).run_local()` 为例：

### Step 1: DockerBenchmark.run_local() — `docker_runner.py:129`
```python
def run_local(self):
    from ._local_eval import run_evaluation   # 导入本地执行引擎

    for dataset in self.datasets:             # ["synthetic"]
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb", "club"],
            n_steps=2000,
            n_runs=3,
            n_arms=25,
            perspectives=["reward", "regret", ...],
        )
```

### Step 2: run_evaluation() — `_local_eval.py:79`
```python
def run_evaluation(...):
    data = _load_dataset("synthetic")   # → DataBundle(50 users, 200 items, dim=20)
    seeds = [0, 1, 2]                    # 3 runs

    for agent_name in ["linucb", "club"]:
        runs = []
        for seed in [0, 1, 2]:
            r = _run_single("linucb", data, n_arms=25, n_steps=2000, seed=0, ...)
            runs.append(r)

        results["linucb"] = _aggregate(runs, perspectives, n_steps=2000)
```

### Step 3: _run_single() — `_local_eval.py:38`
```python
def _run_single(agent_name, data, n_arms, n_steps, seed, perspectives):
    # 1. 创建环境
    env = ClusteringBanditEnv(n_arms=25, dim=20, n_users=50, seed=0)

    # 2. 创建 agent
    agent = AGENT_TABLE["linucb"](n_arms=25, dim=20)

    # 3. 创建 trackers
    trackers = [
        RegretTracker(),                  # 核心：每步遗憾
        RewardTracker(),                  # 核心：每步奖励
        TimeTracker(),                    # 核心：墙钟时间
        NormalizedRegretTracker(),        # regret 维度附加
        RankingTracker(),                 # ranking 维度
        DiversityTracker(ild_window=50),  # diversity 维度
        FairnessTracker(n_users=50, n_arms=25),  # fairness 维度
        ColdStartTracker(cold_steps=200), # cold_start 维度
    ]

    # 4. 运行评估循环
    raw = Evaluator(env, agent, trackers).run(n_steps=2000)
    # raw = {
    #     "regret": {"per_step_regret": [...], "cumulative_regret": 1181.6, ...},
    #     "reward": {"per_step_reward": [...], "cumulative_reward": 182.2, ...},
    #     "time":   {"total_seconds": 2.92},
    #     "ranking": {"hit_rate": 0.077, "ctr": 0.54, "ndcg_at_1": 0.65, ...},
    #     "diversity": {"arm_coverage": 25, "entropy": 3.2, "ild": 0.82, ...},
    #     "fairness": {"reward_gini": 0.37, "exposure_gini": 0.06, ...},
    #     "cold_start": {"cold_start_reward": 15.3, "convergence_step": -1, ...},
    #     "normalized_regret": {"normalized_regret_ratio": 0.85, ...},
    # }

    # 5. 重组为 perspective 视图
    perspectives = compute_perspectives(raw, ["reward", "regret", ...])
    return {"raw_metrics": raw, "perspectives": perspectives}
```

### Step 4: Evaluator.run() — `evaluator.py:59`
```python
def run(self, n_steps):
    context = env.reset(); env.get_context()
    t0 = time.time()

    for t in range(1, 2001):
        action = agent.select_arm(context)      # agent 选择一个 arm
        raw_step = env.step(action)              # 环境返回 reward
        step = _TrackerStep(
            reward=raw_step.reward,              # 实际得到的奖励
            opt_reward=raw_step.opt_reward,      # 最优 arm 的奖励
            opt_action=raw_step.opt_action,      # 最优 arm 的 index
            info=raw_step.info,                  # {"user_id": 3, "mean_arm_reward": 0.15}
        )

        agent.update(context, action, reward)    # agent 学习

        for tracker in trackers:
            tracker.on_step(t, context, action, step)  # 每个 tracker 记录数据

        context = env.get_context()              # 下一轮的 context

    elapsed = time.time() - t0
    return {tracker.name: tracker.get_results() for tracker in trackers}
```

### Step 5: _aggregate() — `_local_eval.py:121`
```python
# 输入: 3 个 seed 的 run 结果列表
# 输出: 跨 seed 聚合的均值 ± 标准差

agg = {
    "cumulative_reward": {"mean": 182.2, "std": 65.0, "min": 126.4, "max": 274.8},
    "cumulative_regret": {"mean": 1181.6, "std": 18.0, ...},
    "time": {"total_seconds_mean": 2.92, "per_step_ms": 1.46},
    "reward_curve": {"mean": [0.1, 0.12, ...], "std": [0.05, ...]},  # 2000 个点
    "perspectives": {
        "ranking":   {"hit_rate": {"mean": 0.077, "std": 0.003}, ...},
        "fairness":  {"reward_gini": {"mean": 0.37, "std": 0.01}, ...},
        "diversity": {"ild": {"mean": 0.82, "std": 0.02}, ...},
    },
}
```

### Step 6: _rankings() — `_local_eval.py:182`
```python
# 对每个维度排序 agent

rankings = {
    "reward":        [{"rank": 1, "agent": "club", "score": 182.2},
                      {"rank": 2, "agent": "linucb", "score": 22.8}],
    "regret":        [{"rank": 1, "agent": "club", "score": 1181.6}, ...],
    "hit_rate":      [{"rank": 1, "agent": "club", "score": 0.077}, ...],
    "user_fairness": [{"rank": 1, "agent": "club", "score": 0.37}, ...],  # Gini 低 = 更公平
    "diversity":     [{"rank": 1, "agent": "club", "score": 0.90}, ...],
}
```

---

## 核心类和函数详解

### DockerBenchmark (`docker_runner.py`)

```python
class DockerBenchmark:
    """宿主机侧编排器。核心属性："""
    datasets: List[str]       # ["movielens", "yelp", "synthetic"]
    agents: List[str]         # ["linucb", "club", ...]
    n_steps: int              # 每次评估的交互轮数
    n_runs: int               # 随机种子数（用于统计显著性）
    n_arms: int               # 每轮候选 arm 数量
    perspectives: List[str]   # 评估维度列表

    def run_local(self):
        """不需要 Docker，直接在本进程内执行评估。"""
        # 调用 _local_eval.run_evaluation()
        # 返回 {"meta": ..., "per_dataset": {...}, "cross_dataset_rankings": {...}}

    def run(self):
        """启动 Docker 容器执行（公平计时）。"""
        # 为每个 dataset 启动一个隔离的容器
        # docker run --cpus 2 --memory 4g --rm ...

    def print_summary(self, report):
        """打印人可读的对比表格。"""

    def save_report(self, report, path):
        """保存 JSON 报告到文件。"""
```

### Evaluator (`evaluator.py`)

```python
class Evaluator:
    """核心评估循环。不关心具体指标——指标由 Tracker 插件实现。"""

    def run(self, n_steps) -> Dict[str, Any]:
        """
        关键数据流（每一步）:

        context: ArmContext
          ├── features: np.ndarray (n_arms, dim)  — 每个 arm 的特征向量
          └── user_id: int                        — 当前用户 ID

        action: int — agent 选的 arm index (0 到 n_arms-1)

        step: _TrackerStep
          ├── reward: float      — 选中 arm 的实际奖励
          ├── opt_reward: float  — 最优 arm 的奖励（oracle）
          ├── opt_action: int    — 最优 arm 的 index
          └── info: dict         — 附加信息
                ├── user_id: int
                ├── mean_reward: float       — 选中 arm 的期望奖励（无噪声）
                └── mean_arm_reward: float   — 所有 arm 的平均奖励（用于 NRR）
        """
```

### create_perspective_trackers (`perspectives.py:641`)

```python
def create_perspective_trackers(
    perspectives,      # ["reward", "regret", "ranking", ...]
    n_users=50,        # 传给 FairnessTracker
    n_arms=0,          # 传给 FairnessTracker（包含零曝光 item）
    cold_steps=200,    # 传给 ColdStartTracker
    ild_window=50,     # 传给 DiversityTracker
) -> List[BaseTracker]:
    """
    映射关系:
      "ranking"    → RankingTracker()
      "diversity"  → DiversityTracker(ild_window=50)
      "fairness"   → FairnessTracker(n_users=50, n_arms=25)
      "cold_start" → ColdStartTracker(cold_steps=200)
      "regret"     → NormalizedRegretTracker()

    注意: "reward", "regret", "efficiency" 使用的是核心 Tracker
    (RegretTracker, RewardTracker, TimeTracker)，由 _run_single()
    直接创建，不经过这个工厂。
    """
```

---

## 7 个评估维度的 Tracker 详解

### 1. RegretTracker + RewardTracker + TimeTracker (核心三件套)

```
位置: src/bandit_lib/core/tracker.py
始终创建，不受 perspectives 参数影响。

RegretTracker:
  on_step: _per_step.append(max(0, opt_reward - reward))
  输出:    per_step_regret: [0.3, 0.1, ...]    — 每步遗憾
           cumulative_regret: 1181.6             — 累积遗憾
           avg_regret: 0.59                      — 平均遗憾

RewardTracker:
  on_step: _rewards.append(reward)
  输出:    per_step_reward: [0.5, -0.2, ...]
           cumulative_reward: 182.2
           avg_reward: 0.091

TimeTracker:
  on_step: (不做事)
  输出:    total_seconds: 2.92     — 由 Evaluator 在循环结束后设置
```

### 2. RankingTracker — RecSys 准确率

```
位置: perspectives.py:70-152
维度名: "ranking"
论文: RecBole (CIKM 2021), LinUCB (Li WWW 2010)

on_step 逻辑:
  _n += 1                                          # 总步数
  if action == opt_action: _hit_sum += 1            # 命中最优 arm
  if reward > 0: _pos_count += 1                    # 正奖励计数
  若 reward 和 opt_reward 均非负:
      _ndcg_sum += min(1, reward/opt_reward)         # NDCG@1

输出:
  hit_rate:     _hit_sum / _n        — 选中最优 arm 的比例
  positive_reward_rate: _pos_count / _n — 任意反馈下的正奖励比例
  ctr:          _pos_count / _n      — 仅显式 binary/Bernoulli feedback 可用
  ndcg_at_1:    _ndcg_sum / _n       — 仅非负奖励环境可用
  pct_optimal:  同 hit_rate          — Sutton & Barto 风格

不满足指标前提时，值为 null，聚合报告标记 available=false 并给出原因。

内存: O(1) — 只维护 5 个计数器，不存列表
```

### 3. DiversityTracker — 探索多样性

```
位置: perspectives.py:165-258
维度名: "diversity"
论文: Elliot (SIGIR 2021), Ziegler (WWW 2005)

on_step 逻辑:
  _counts[action] += 1                        # arm 选择频率
  如果有 features: 保存最近 50 步的特征向量   # 用于 ILD

输出:
  arm_coverage:       len(_counts)         — 选过多少个不同的 arm
  entropy:            -Σ p_i log(p_i)      — Shannon 熵
  normalized_entropy: entropy / log(n)     — 归一化到 [0,1]
  gini_simpson:       1 - Σ p_i²           — 两次随机选择不同 arm 的概率
  ild:                ILD 公式（见下）       — 列表内多样性

ILD 计算 (_compute_ild):
  取最近 50 步选中的 arm 特征向量
  两两计算 cosine distance: 1 - cos_sim(f_i, f_j)
  返回平均值

  直觉: ILD 高 = agent 选的 arm 特征差异大 = 推荐结果多样
  直觉: ILD 低 = agent 反复选相似的 arm

内存: O(ild_window * dim) — 默认 50*20 = 1000 个 float
```

### 4. FairnessTracker — 用户+商品公平性

```
位置: perspectives.py:271-361
维度名: "fairness"
论文: Patil (AAAI 2020), Wang (ICML 2021), Jurity

on_step 逻辑:
  用户侧: _user_rewards[user_id].append(reward)    # 每个用户的奖励列表
  商品侧: _arm_counts[action] += 1                  # 每个 arm 被选次数

get_results 逻辑:

  用户侧:
    per_user_cum = [sum(rewards) for user in _user_rewards]  # 每用户累积奖励
    reward_gini = Gini(per_user_cum)      — 用户间奖励分配的不平等程度
    reward_cv   = std/mean                — 变异系数
    bottom_10%  = mean(排序后最低 10%)    — 最差 10% 用户的平均奖励

  商品侧 (关键: 包含零曝光 item):
    all_counts = [选中的 arm 计数] + [0] * (n_arms - n_selected)
    exposure_gini    = Gini(all_counts)   — 曝光分配的不平等
    exposure_entropy = -Σ p_i log(p_i)    — 曝光的 Shannon 熵

  为什么要包含零曝光 item?
    如果 25 个 arm 中只有 5 个被选过，不补零的话 Gini 只反映这 5 个
    之间的分配，忽略了 20 个完全没被推荐的 item → 虚假公平

内存: O(n_users + n_arms_selected) — 每用户一个列表
```

### 5. ColdStartTracker — 冷启动和收敛

```
位置: perspectives.py:373-475
维度名: "cold_start"
论文: Ma et al. 2025, Slivkins 2019

on_step 逻辑:
  count += 1
  if count <= keep_steps:                  # 前 max(200, 100) 步
      _rewards.append(reward)              # 保留完整数据
      _regrets.append(regret)
  # 始终维护 ring buffer (最近 50 步):
  _late_buffer[count % window] = reward

get_results 逻辑:
  cold_start_reward = sum(_rewards[:200])   — 前 200 步的总奖励
  cold_start_regret = sum(_regrets[:200])   — 前 200 步的总遗憾
  convergence_step  = _convergence()        — 收敛步数（-1=未收敛）
  learning_rate     = late_avg / early_avg  — 学习速率
                                              > 1 = 越来越好
                                              < 1 = 越来越差
                                              ≈ 1 = 已稳定

_convergence 算法:
  对 _rewards 做滑动平均（窗口=50）
  找到第一个 i 使得 |rolling[i] - mean(rolling[i-50:i])| / |mean| < 0.01
  即：滑动平均变化 < 1% 时认为收敛

内存: O(keep_steps + window) — 不再无限增长
```

### 6. NormalizedRegretTracker — CLUB 风格归一化

```
位置: perspectives.py:486-538
维度名: "regret" (附加到 regret 维度)
论文: CLUB (Gentile ICML 2014)

on_step 逻辑:
  instant_regret = max(0, opt_reward - reward)        # 算法的遗憾
  _reg.append(instant_regret)

  # 随机策略的遗憾:
  if info 里有 "mean_arm_reward":                     # 精确值（环境提供）
      random_regret = opt_reward - mean_arm_reward
  else:
      NRR 不可用                                      # 不猜测其余 arm 的奖励
  _rand.append(max(0, random_regret))

get_results:
  NRR = sum(_reg) / sum(_rand)

  若缺少 mean_arm_reward 或随机策略累计遗憾为 0，NRR 为 null，
  聚合报告标记 available=false；累计遗憾仍正常报告。

  直觉:
    NRR < 1  →  算法比随机好（遗憾更少）
    NRR = 1  →  算法和随机一样差
    NRR > 1  →  算法比随机还差（早期探索阶段可能出现）
```

---

## JSON 输出格式

```json
{
  "meta": {
    "dataset": "synthetic",
    "agents": ["linucb", "club"],
    "n_steps": 2000,
    "n_runs": 3,
    "n_arms": 10,
    "dim": 8,
    "reward_mode": "linear",
    "perspectives": ["reward", "regret", "ranking", "fairness", "diversity"],
    "total_wall_time_seconds": 8.5,
    "timestamp": "2026-04-14T02:30:00Z"
  },

  "results": {
    "linucb": {
      "cumulative_reward": {"mean": 22.8, "std": 40.5, "min": -18.9, "max": 58.4},
      "cumulative_regret": {"mean": 1288.4, "std": 12.3, ...},
      "time": {"total_seconds_mean": 0.26, "per_step_ms": 0.13},

      "reward_curve": {"mean": [0.1, 0.12, ...], "std": [0.05, ...]},
      "regret_curve": {"mean": [0.5, 1.1, ...], "std": [0.1, ...]},

      "perspectives": {
        "reward":    {"cumulative_reward": 22.8, "avg_reward": 0.011},
        "regret":    {"cumulative_regret": 1288.4, "normalized_regret_ratio": 0.92},
        "ranking":   {"hit_rate": {"mean": 0.044, "std": 0.003},
                      "ctr": {"mean": 0.504, "std": 0.01},
                      "ndcg_at_1": {"mean": 0.65, "std": 0.02}},
        "fairness":  {"reward_gini": {"mean": 0.40, "std": 0.01},
                      "exposure_gini": {"mean": 0.10, "std": 0.02}},
        "diversity": {"arm_coverage": {"mean": 25, "std": 0},
                      "ild": {"mean": 0.99, "std": 0.01}}
      }
    },
    "club": { ... }
  },

  "rankings": {
    "reward":        [{"rank": 1, "agent": "club", "score": 182.2}, ...],
    "regret":        [{"rank": 1, "agent": "club", "score": 1181.6}, ...],
    "hit_rate":      [{"rank": 1, "agent": "club", "score": 0.077}, ...],
    "user_fairness": [{"rank": 1, "agent": "club", "score": 0.37}, ...],
    "diversity":     [{"rank": 1, "agent": "linucb", "score": 0.90}, ...]
  }
}
```

---

## Docker 容器化细节

### Dockerfile (30 行)

```dockerfile
# Stage 1: builder — 安装编译工具，编译 C 扩展
FROM python:3.11-slim AS builder
  pip install --prefix=/install .     # 标准安装（非 editable）

# Stage 2: runtime — 只复制安装好的包，不含 gcc
FROM python:3.11-slim AS runtime
  COPY --from=builder /install /usr/local   # 只有运行时依赖
  useradd bandit                             # 非 root 用户
  USER bandit                                # 安全性
  ENTRYPOINT ["python", "/app/entrypoint.py"]

# Stage 3: gpu — 在 runtime 基础上加 CUDA PyTorch
FROM runtime AS gpu
  pip install torch --index-url .../cu121
```

### docker-compose.yml — 资源隔离

```yaml
eval-movielens:
  build: { context: .., dockerfile: docker/Dockerfile }
  volumes: ["../data:/data:ro"]      # 数据只读挂载
  environment: [OMP_NUM_THREADS=1]   # 单线程（公平计时）
  deploy:
    resources:
      limits:
        cpus: "2"        # 限制 2 核
        memory: 4G       # 限制 4GB 内存
```

### 为什么用 Docker?

1. **公平计时**: `--cpus 2` + `OMP_NUM_THREADS=1` 确保每个算法在相同硬件条件下运行
2. **可复现**: 固定 Python 3.11 + 固定依赖版本，消除环境差异
3. **隔离**: 算法之间不共享内存/缓存，互不干扰

---

## 关键参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--n-arms` | 10 | 每轮候选 arm 数量 |
| `--dim` | 0 (=数据原始维度) | SVD 特征维度，截取前 d 个 |
| `--reward-mode` | lookup | `lookup`=真实评分(范式B), `linear`=点积(范式A) |
| `--steps` | 5000 | 交互轮数 |
| `--runs` | 5 | 随机种子数 |

### n_arms 与 dim 的含义

```
SVD 分解得到 user/item features，维度 = svd_dim (如 10)
--dim 6 → 只取前 6 个 SVD 分量（截断，降低维度）
--dim 0 → 使用数据原始的全部 SVD 维度

每轮评估:
  从 item pool 中采样 n_arms 个候选 → agent 选一个
  lookup 模式: 只从该用户有真实评分的 item 中采样
  linear 模式: 从全部 item 中随机采样
```

### SVD 特征不加 bias 列

早期版本跟随 LOCB/EE-Net 在 SVD 特征后拼接 `1/√2` 常数列。
已移除——SVD 的第一个奇异向量本身已捕获全局偏置，不需要额外截距。
`--dim 10` 现在就是纯粹的 10 个 SVD 分量。

---

## 常见调用方式

```python
# 1. 最简单——本地跑 synthetic
from bandit_lib import DockerBenchmark
bench = DockerBenchmark(datasets=["synthetic"], agents=["linucb", "club"])
report = bench.run_local()
bench.print_summary(report)

# 2. 预处理数据 + 自定义参数
bench = DockerBenchmark(
    datasets=["movielens"],
    agents=["linucb", "ucb1", "club", "sclub", "unicorn"],
    n_steps=5000, n_runs=5, n_arms=10, dim=8,
    reward_mode="linear",
    data_dir="data/processed/movielens_5000x5000",
    perspectives=["reward", "regret", "efficiency", "ranking",
                   "fairness", "diversity", "cold_start"],
)
report = bench.run_local()
bench.save_report(report, "results/full_report.json")

# 3. CLI (默认走 Docker, 不可用时 fallback local)
bandit-lib benchmark \
    --datasets movielens \
    --data-dir data/processed/movielens_5000x5000 \
    --agents linucb club sclub \
    --n-arms 10 --dim 6 --reward-mode linear \
    --steps 2000 --runs 3 \
    --perspectives reward regret ranking

# 4. Docker（真正隔离）
docker compose -f docker/docker-compose.yml run --rm eval-movielens
```
