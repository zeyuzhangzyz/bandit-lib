# bandit_lib 通用指南 / General Guide

> 本文档为中英对照，面向“快速上手 + 复现实验 + 扩展研究”三个目标。  
> This bilingual guide targets three goals: quick start, reproducible experiments, and research extension.

## 1. 项目定位 / Project Scope

**中文**  
`bandit_lib` 是一个用于比较多类 Bandit 算法（Classical / Clustering / Neural）的实验框架。  
核心设计是“实验优先（experiment-first）”：先定义可复现实验配置，再统一跑评测、可视化、报告导出。

**English**  
`bandit_lib` is an experiment-first framework for benchmarking multiple bandit families
(Classical / Clustering / Neural).  
The design centers on reproducible experiment configs with unified evaluation, visualization,
and report export.

## 2. 安装与基础检查 / Installation and Sanity Check

```bash
pip install -e .
python -m unittest discover -s tests -p "test_*.py"
```

## 3. 三条推荐使用路径 / Three Recommended Workflows

### A. 快速比较算法 / Quick Agent Comparison

```bash
python -m bandit_lib.cli run --agents linucb ucb1 egreedy thompson --env synthetic --steps 2000 --runs 3
```

### B. 探索参数扫描（推荐） / Exploration Parameter Scan (Recommended)

```bash
python -m bandit_lib.cli explore --agents linucb ucb1 egreedy thompson --env synthetic --steps 2000 --runs 3 --output results/explore
```

### C. 交互式可视化 / Interactive Dashboard

```bash
python examples/experiment_dashboard.py
```

## 4. 核心接口说明 / Core API Cheatsheet

### `run_experiment(...)`
- 输入 / Input:
  - `agents`, `env`, `n_steps`, `n_runs`, `n_arms`, `dim`
  - `agent_params`, `env_params`
  - `metrics`, `parallel`, `n_jobs`
- 输出 / Output:
  - `ExperimentResult`（包含每个 agent/seed 的运行结果）

### `run_exploration_benchmark(...)`
- 输入 / Input:
  - `agents` + 环境配置
- 功能 / What it does:
  - 自动扫描探索参数（`alpha/c/epsilon/v`）
  - 返回每个 agent 的最佳探索参数配置
- 输出 / Output:
  - `ExplorationReport`（可导出 JSON + Markdown）

## 5. 常见调试检查单 / Debug Checklist

**中文**  
1. 先用小规模配置（`steps<=100`, `runs<=2`）验证通路。  
2. 检查 `env_params` 键名是否匹配环境构造参数（例如 `n_user_clusters` vs `user_clusters`）。  
3. 如果图像报错，优先检查 per-step 序列长度和窗口大小。  
4. 并行异常时，先串行复现（`parallel=False`）再定位。

**English**  
1. Start small (`steps<=100`, `runs<=2`) to validate the pipeline.  
2. Verify `env_params` keys match environment constructor args exactly
   (e.g., `n_user_clusters` vs `user_clusters`).  
3. For plotting errors, check per-step sequence lengths and smoothing windows.  
4. Reproduce in sequential mode before debugging parallel issues.

## 6. 研究扩展建议 / Research Extension Suggestions

**中文**  
1. 把“探索强度”作为主变量，固定其余参数，先做稳健对比。  
2. 分环境（`synthetic / clustering / heterogeneous`）做分层结论。  
3. 报告同时给 regret 与 reward，避免单一指标偏差。  
4. 保留失败实验日志，后续可用于鲁棒性分析。

**English**  
1. Treat exploration strength as the primary variable while fixing other factors.  
2. Report stratified findings across environments (`synthetic / clustering / heterogeneous`).  
3. Always include both regret and reward to avoid one-metric bias.  
4. Keep failed-run logs for robustness diagnostics.

## 7. 建议目录规范 / Suggested Folder Convention

```text
results/
  exploration/
    synthetic/
    clustering/
  ablation/
  papers/
docs/
  DATA.md
  GENERAL_GUIDE_ZH_EN.md
```

