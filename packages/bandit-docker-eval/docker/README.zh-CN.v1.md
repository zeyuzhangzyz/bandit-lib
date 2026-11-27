# Docker Eval V1 说明

冻结日期：2026-04-16

这份文档对应已经冻结的 `docker eval v1`。后续主线 `benchmark` 可以继续演进，但 `v1` 这条线尽量不改外部契约。

## 稳定命令

- `bandit-lib benchmark-v1`
- `bandit-lib docker-eval-v1`

## 稳定配置与输出

- 默认配置示例：[`configs/docker_benchmark_v1.yaml`](../configs/docker_benchmark_v1.yaml)
- 默认镜像：`bandit-eval:v1`
- 默认结果文件：`results/benchmark_report_v1.json`

## V1 的主要文件

- 宿主机调度：`src/bandit_lib/evaluation/v1/docker_runner.py`
- 共享 runtime：`src/bandit_lib/evaluation/v1/benchmark_runtime.py`
- 配置解析：`src/bandit_lib/evaluation/v1/benchmark_config.py`
- 本地 fallback：`src/bandit_lib/evaluation/v1/_local_eval.py`
- 容器入口：`docker/entrypoint_v1.py`
- 镜像定义：`docker/Dockerfile.v1`

## 推荐用法

本地 smoke test：

```bash
bandit-lib benchmark-v1 --local --config configs/docker_benchmark_v1.yaml --group quick
```

Docker 评测：

```bash
bandit-lib benchmark-v1 --config configs/docker_benchmark_v1.yaml --group quick --build
```

## V1 的稳定约定

以下内容视为 `v1` 的外部契约，后续尽量不随手改：

- 命令名：`benchmark-v1` / `docker-eval-v1`
- 默认镜像名：`bandit-eval:v1`
- 默认结果文件名：`benchmark_report_v1.json`
- 配置入口：`configs/docker_benchmark_v1.yaml`
- 挂载目录约定：
  - 数据：`/data`
  - 结果：`/results`
- 报告元信息中的关键字段：
  - `dataset`
  - `agents`
  - `n_steps`
  - `n_runs`
  - `requested_n_runs`
  - `completed_runs`
  - `failed_runs`
  - `perspectives`

## V1 的目标

- 给服务器评测一条稳定、可复现的 Docker 接口
- 给后续主线演进留出空间
- 让“固定版本复现实验”和“继续开发 benchmark”两件事彻底分开

如果你后面想继续扩展功能，请改当前版 `benchmark`。如果你要保住一条长期稳定的评测接口，请继续使用 `benchmark-v1`。 
