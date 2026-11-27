# 真实日志回放与离策略评测

本文说明 `mode: replay` 的数据契约、反馈语义、估计器、非平稳分析和
结果解释。它解决的是「只观察到历史策略实际展示动作的 reward」这一类
logged contextual bandit 问题，不等同于从评分矩阵查询任意 `(user,item)`
的模拟环境。

## 1. 首先区分三类数据

1. **完整反馈/模拟器**：每轮能得到所有候选动作的真实 reward，可以计算
   oracle regret。现有 `linear` 环境属于这一类。
2. **用户-物品评分三元组**：只有 `(user,item,rating)`，通常没有当时曝光的
   候选集合，也没有日志策略选择该 item 的概率。这类数据可以做探索性匹配
   回放，但不能自动声称 IPS 无偏。
3. **logged bandit feedback**：每条事件至少有候选上下文、实际展示动作和
   reward；做重要性采样还必须有 logging propensity。`mode: replay` 的正式
   输入是这一类。

把第 2 类数据当成第 3 类，会同时伪造曝光集合和 logging policy，是本实现
默认拒绝 legacy triplet adapter 的原因。

## 2. 事件契约

`LoggedBanditEvent` 的核心字段如下：

| 字段 | 含义 | 是否必需 |
|---|---|---|
| `context.features` | 本事件候选动作特征，形状 `(K_t,d)` | 是 |
| `context.task_id` / `user_id` | 任务或用户标识 | 建议 |
| `logged_action` | 日志实际展示动作在候选集中的局部下标 | 是 |
| `reward` | 该动作得到的真实反馈 | 是 |
| `propensity` | logging policy 选择 `logged_action` 的概率 | IPS/SNIPS/DR 必需 |
| `behavior_probabilities` | logging policy 对所有候选动作的概率向量 | 可选；用于完整 support 检查 |
| `reward_estimates` | 外部 reward model 对所有动作的估计 `q_hat(x,a)` | DM/DR 必需 |
| `timestamp` | 可比较的数值时间戳 | 非平稳按时间审计时建议 |
| `event_id` | 可追溯到原日志的稳定 ID | 建议 |

所有 reward、propensity、概率向量和特征都会检查有限性、形状与范围。
`propensity` 必须在 `(0,1]`。若同时给出完整 behavior 概率，它必须与
`behavior_probabilities[logged_action]` 一致。

源对象必须可重复迭代：每次调用 `iter_events()` 都从同一不可变快照的开头
按相同顺序产生事件。这保证不同 agent 和配对 seed 看到相同日志。框架会把
context 深拷贝后再交给 agent，agent 的原地修改不会污染其他 run。

### 常用列式适配器

`ItemCandidateLoggedBanditStream` 接受数组或列表形式的候选 item ID、局部
logged action、reward、propensity、user 和 timestamp。原始日志若保存的是
全局 `logged_item_id`，使用
`ItemCandidateLoggedBanditStream.from_logged_item_ids(...)`，它会严格确认
logged item 在候选集合中恰好出现一次。

预处理目录也可直接放置以下文件：

```text
user_features.npy
item_features.npy
interactions.npy                     # 可为空 (0,3)
meta.json
logged_candidate_items.npy           # 必需，(N,K)，全局 item id
logged_actions.npy                    # 与 logged_item_ids.npy 二选一，(N,)
logged_item_ids.npy
logged_rewards.npy                    # 必需，(N,)
logged_propensities.npy               # IPS/SNIPS/DR 必需
logged_user_ids.npy                   # 可选
logged_timestamps.npy                 # 可选
logged_behavior_probabilities.npy     # 可选，(N,K)
logged_reward_estimates.npy           # DM/DR 必需，(N,K)
logged_event_ids.npy                  # 可选
```

当前内置 `.npy` 布局面向固定大小候选集。候选集大小变化时，请由 dataset
plugin 构造 `ItemCandidateLoggedBanditStream`；其内部支持变长候选列表。

## 3. 反馈与 agent 状态

每条日志事件按以下顺序处理：

1. 把候选 context 交给 target agent。
2. 得到 agent 实际选择的动作，以及可选的 target 概率向量
   `pi_t(a|x_t)`。
3. 用日志的 `a_t`、`r_t`、`p_t` 更新 OPE 充分统计量。
4. 只有当 agent 实际选择等于日志动作时，才调用
   `agent.update(context, action, reward)`。

默认 `update_mode: matched` 因而不会泄漏未选择动作的 reward。评测固定、
不学习的 policy 时，可使用 `update_mode: none`。

对于随机 target policy，首选原子 `Decision` 协议：

```python
from bandit_docker_eval import Decision

def select_decision(self, context):
    probabilities = self.policy_distribution(context)
    action = self.rng.choice(len(probabilities), p=probabilities)
    return Decision(action=action, probabilities=probabilities)
```

`probabilities` 必须与当前候选顺序对齐、非负且和为 1；框架会复制并设为
只读，选中动作的概率即 propensity。旧 agent 仍可实现下面任一路径：

```python
def action_probabilities(self, context):
    """纯函数：返回与 context 候选顺序对齐的概率向量。"""

def select_arm_with_probabilities(self, context):
    """原子地返回 (sampled_action, probability_vector)。"""
```

如果都没有，框架把 `select_arm` 视作确定性 policy，并使用 one-hot target
概率。报告中的 `policy.probability_api` 会记录实际采用的路径。

需要注意：adaptive agent 的状态只由 accepted/matched 事件推进。这是经典
rejection replay 的轨迹语义；IPS/SNIPS 评估的是这些依次产生的 policy
snapshot。它不应被解释成「利用了每条历史 reward 训练后的部署学习曲线」。

## 4. 估计器

记日志事件数为 `n`，日志动作为 `a_t`，reward 为 `r_t`，logging propensity
为 `p_t(a_t|x_t)`，target 概率为 `pi_t(a_t|x_t)`，重要性权重为

```text
w_t = pi_t(a_t|x_t) / p_t(a_t|x_t).
```

实现支持：

- **Replay**：只对 target 实际选择与日志动作相同的事件取 reward 均值。
  其有效性依赖兼容的随机 logging 设计；报告同时给出 match rate 和更新数。
- **IPS**：`(1/n) * sum_t w_t r_t`。
- **SNIPS**：`sum_t w_t r_t / sum_t w_t`。它通常更稳定，但属于自归一化
  估计，不能简单称为有限样本无偏。
- **DM**：`(1/n) * sum_t sum_a pi_t(a|x_t) q_hat_t(a)`。
- **DR**：
  `(1/n) * sum_t [sum_a pi_t(a|x_t) q_hat_t(a) +
  w_t (r_t - q_hat_t(a_t))]`。

DM/DR 的 `q_hat` 必须由 dataset 明确提供。框架不会在同一份日志上偷偷拟合
reward model。正式结果应优先使用时间切分或 cross-fitting 生成的 out-of-fold
预测，并把训练数据/模型版本写进 dataset provenance。

若设置 `weight_clip`，原始估计不变，报告额外写入 `clipped_estimators`，并
记录被截断事件比例、移除的权重质量和 clipped ESS。这样不会把有偏 clipped
估计静默覆盖原始 IPS/DR。

置信区间目前是逐事件贡献的 normal approximation。时间相关、adaptive
policy 或明显非平稳时，它只是诊断性区间；不能替代 block bootstrap、
confidence sequence 或针对具体 logging 设计的理论区间。

## 5. Overlap、support 与方差诊断

每次 replay 都报告：

- 最小 logging propensity；
- 最大 importance weight；
- `ESS = (sum w)^2 / sum(w^2)` 及 ESS 比例；
- target 在 logged action 上的平均概率；
- zero-weight 事件数；
- clipping 比例与质量（若启用）；
- support 检查级别和违规数。

只有 `propensity` 时，只能确认被记录动作本身的概率为正，无法知道 target
是否把概率分给 logging policy 永远不会选的其他动作。提供完整
`behavior_probabilities` 后，`strict_support: true` 会在发现 target 正质量落在
零 behavior support 上时立即失败。不要仅凭一个 OPE 点估计排名；ESS 过低、
最大权重过大或 support 不完整时应标记结果不可用于结论。

## 6. 非平稳机制（默认关闭）

真实流始终保持 source order，不进行 shuffle。若事件带 timestamp，默认检查
其非递减；缺失 timestamp 时仍可按事件索引回放。

```yaml
evaluation:
  mode: replay
  replay:
    nonstationary:
      enabled: true
      window_size: 10000
      half_life: 20000
      require_timestamps: true
```

启用后会：

1. 按 source order 输出互不重叠的窗口估计、match rate 和 ESS；
2. 给出首尾变化、最大相邻窗口变化、窗口标准差和线性斜率；
3. 如果设置 `half_life`，输出按事件半衰期指数衰减的近期加权点估计。

窗口只用于观测，不会重置 agent，也不会更改 feedback。`drift_summary` 是
描述性信号，不是变化点显著性检验。需要比较两个时间段时，应把时间边界、
数据抽取版本和窗口选择预先写入实验配置，避免看完曲线再挑区间。

## 7. 结果结构

每个单 seed 的 `raw_metrics.off_policy` 包含：

```text
n_events / matched_events / updates / match_rate
estimators.{replay,ips,snips,dm,dr}
primary_estimator / primary_value
importance_weights
support
clipped_estimators / clipping             # 可选
source / policy / confidence / warnings
nonstationary                              # enabled=false 或窗口结果
```

多 seed 聚合后位于 `results.<agent>.off_policy`。排名只使用配置中明确的
`primary_estimator`，不会把 replay reward 填进 `cumulative_reward`，也不会
伪造 counterfactual regret。不同 estimator、不同日志 support 或不同时间窗口
的数字不应放进同一排名。

## 8. 正式结果检查清单

- [ ] 候选集合来自真实曝光请求，而不是事后负采样。
- [ ] `logged_action` 是候选集合内的局部下标，item identity 可追溯。
- [ ] propensity 来自实际 logging policy，并与随机化实现一致。
- [ ] 数据按真实事件顺序重放，timestamp 无逆序。
- [ ] target policy 的 support 被 logging policy 覆盖。
- [ ] ESS、最大权重、zero-weight 比例和 clipping 均已报告。
- [ ] DR 的 reward estimates 是 out-of-fold / cross-fitted 或来自独立训练集。
- [ ] adaptive agent 只在匹配事件收到 reward，未发生反事实反馈泄漏。
- [ ] 非平稳窗口和 half-life 在看结果前确定，且默认关闭。
- [ ] 报告记录 dataset snapshot、运行配置、seed、Git commit 和输出路径。

方法背景可参考 Li et al. 的 rejection replay、Dudik et al. 的 doubly robust
估计以及 Swaminathan & Joachims 的 self-normalized estimator：

- <https://arxiv.org/abs/1003.5956>
- <https://arxiv.org/abs/1103.4601>
- <https://www.cs.cornell.edu/~tj/publications/swaminathan_joachims_15d.pdf>
- <https://arxiv.org/abs/1210.4862>
