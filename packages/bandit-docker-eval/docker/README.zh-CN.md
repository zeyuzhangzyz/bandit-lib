# Docker Eval 说明

这份文档介绍当前持续演进中的 `docker eval` / `benchmark` 环境。

如果你需要已经冻结的稳定接口，请直接看：

- [docker/README.zh-CN.v1.md](README.zh-CN.v1.md)
- [docker/README.zh-CN.v1.1.md](README.zh-CN.v1.1.md)

## 当前版与冻结版的关系

- 当前版命令：`bandit-lib benchmark` / `bandit-lib docker-eval`
- 冻结版 `v1`：`bandit-lib benchmark-v1` / `bandit-lib docker-eval-v1`
- 冻结版 `v1.1`：`bandit-lib benchmark-v1.1` / `bandit-lib docker-eval-v1.1`

设计意图是：

- 当前版继续演进，方便我们加能力、改配置、调结果格式
- `v1` 保持最早冻结的稳定接口
- `v1.1` 在保留冻结思路的前提下，升级到 `uv` 构建链，并验证 `NumPy 2`

## 当前版主要文件

- 宿主机调度：`src/bandit_lib/evaluation/docker_runner.py`
- 共享 runtime：`src/bandit_lib/evaluation/benchmark_runtime.py`
- 配置解析：`src/bandit_lib/evaluation/benchmark_config.py`
- 容器入口：`docker/entrypoint.py`
- 镜像定义：`docker/Dockerfile`

## 当前版环境特征

当前版已经切到：

- `uv` 管理 Python 依赖
- `uv.lock` 锁定依赖版本
- 默认支持 `numpy>=1.26,<3`
- 实际验证过 `NumPy 2`

这意味着当前版更适合：

- 持续开发
- 优化 Docker 构建速度
- 跟随主线一起升级依赖

## 当前版常用命令

本地快速验证：

```bash
uv run bandit-lib benchmark --local --config configs/docker_benchmark.yaml --group quick
```

Docker 评测：

```bash
uv run bandit-lib benchmark --config configs/docker_benchmark.yaml --group quick --build
```

## 当前版默认约定

- 默认镜像：`bandit-eval:latest`
- 默认结果文件：`results/benchmark_report.json`
- 默认构建目标：`docker build --target runtime`
- 默认挂载目录：
  - 数据：`/data`
  - 结果：`/results`
- 默认资源：
  - CPU：`2`
  - 内存：`4g`
  - `OMP_NUM_THREADS=1`

## 什么时候用当前版

适合这些场景：

- 你还在继续改 benchmark 能力
- 你想继续扩展配置 schema
- 你想新增 perspective、指标或报告字段
- 你希望依赖、构建链和 CI 跟主线一起演进

如果你的目标是“固定一版，之后谨慎修改”，优先使用 `v1` 或 `v1.1`。 
