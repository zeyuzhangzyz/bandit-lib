# Docker Eval V1.1 说明

冻结日期：2026-04-16

`v1.1` 是在 `v1` 的稳定接口基础上做的一次小版本升级，目标是：

- 保持冻结线的独立命令和独立镜像
- 把环境管理切到 `uv`
- 明确验证 `NumPy 2` 兼容

## 稳定命令

- `bandit-lib benchmark-v1.1`
- `bandit-lib docker-eval-v1.1`

兼容别名：

- `bandit-lib benchmark-v1_1`
- `bandit-lib docker-eval-v1_1`

## 稳定默认值

- 默认镜像：`bandit-eval:v1.1`
- 默认结果文件：`results/benchmark_report_v1_1.json`
- 默认配置示例：[`configs/docker_benchmark_v1_1.yaml`](../configs/docker_benchmark_v1_1.yaml)

## 主要文件

- 宿主机调度：`src/bandit_lib/evaluation/v1_1/docker_runner.py`
- 共享 runtime：`src/bandit_lib/evaluation/v1_1/benchmark_runtime.py`
- 配置解析：`src/bandit_lib/evaluation/v1_1/benchmark_config.py`
- 本地 fallback：`src/bandit_lib/evaluation/v1_1/_local_eval.py`
- Docker 入口：`docker/entrypoint_v1_1.py`
- Dockerfile：`docker/Dockerfile.v1.1`

## 和 V1 的差异

- `v1` 保持 `pip` 构建链不动
- `v1.1` 改为 `uv` 构建链
- `v1.1` 会在报告元数据里记录：
  - `contract_version = "docker-eval-v1.1"`
  - `environment_manager = "uv"`
  - `numpy_runtime_version`

## 推荐用法

本地 smoke test：

```bash
uv run bandit-lib benchmark-v1.1 --local --config configs/docker_benchmark_v1_1.yaml --group quick
```

Docker 评测：

```bash
uv run bandit-lib benchmark-v1.1 --config configs/docker_benchmark_v1_1.yaml --group quick --build
```

## 适合什么场景

`v1.1` 适合这类需求：

- 你需要一条冻结接口，但不想继续停留在旧的 `pip` 构建链
- 你希望 Docker 评测环境和当前主线一样走 `uv`
- 你希望冻结版已经明确验证过 `NumPy 2`

如果你需要的是“完全保留第一次冻结语义”，用 `v1`。如果你要的是“冻结接口 + 更新环境管理”，用 `v1.1`。 
