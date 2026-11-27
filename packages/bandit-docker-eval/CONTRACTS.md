# Evaluation Contracts

This document explains what "frozen contract" means in `bandit-docker-eval`
and how to add / preserve / consume a contract.

## Definition

A **contract** is a tuple of three things that together make a benchmark
reproducible years later:

1. A **Docker image digest** — e.g. `bandit-eval:v1@sha256:abc...`
   This is the authoritative frozen artifact. The image contains pinned
   interpreter, pinned dependency versions (via `uv.lock` snapshot or pip
   resolve), the bandit-lib source at that point in time, and the entrypoint.

2. A **Dockerfile** — `docker/Dockerfile.vX`
   The recipe that builds the image. Points to a pinned lockfile (or uses
   `pip install` for very old contracts) and a fixed entrypoint.

3. A **Python shell** — `src/bandit_docker_eval/contracts/vX.py`
   A thin subclass of the canonical `BenchmarkConfig` / `DockerBenchmark` /
   `run_evaluation` that:
   - overrides default image tag / output filename / config name
   - stamps `contract_version` (and optionally `environment_manager`,
     `numpy_runtime_version`, …) on the report's `meta` dict
   - does **not** redefine any evaluation logic; it delegates to the shared
     runtime so bug-fixes in main also benefit frozen contracts at rebuild
     time, while already-built images remain bit-identical

## What is NOT the frozen artifact

- Not the Python source — source may evolve. What you run via
  `docker run bandit-eval@sha256:...` is the seal.
- Not the bandit-lib version embedded in the image — that's recorded inside
  the image via the lockfile, but the canonical reference is the image digest.

## Producing a new contract

1. Copy `docker/Dockerfile` → `docker/Dockerfile.vX`, adjust apt / uv / pip
   pins as needed.
2. Copy `src/bandit_docker_eval/contracts/v1.py` → `contracts/vX.py`, update
   `CONTRACT_VERSION`, `IMAGE_TAG`, `DOCKERFILE`.
3. Register the new submodule in `contracts/__init__.py`.
4. Add a CLI alias in `cli.py` (`benchmark-vX`).
5. Copy `tests/test_docker_eval_v1.py` → `tests/test_docker_eval_vX.py`.
6. Build the image: `docker build -t bandit-eval:vX -f eval-pkg/docker/Dockerfile.vX .`
7. Record the digest: `docker inspect bandit-eval:vX --format '{{.Id}}'`
   and commit it to `docker/DIGESTS.md`.
8. Tag the git commit: `git tag docker-eval-vX` and push.

## Consuming a frozen contract

To reproduce historical results:

```bash
# Pull by digest
docker pull bandit-eval@sha256:<recorded-digest>

# Or via the harness
bandit-eval benchmark-vX --config configs/docker_benchmark_vX.yaml
```

Local mode (`--local` or `mode="local"`) bypasses the container — use for
development only; numbers are not reportable.

## What's frozen vs what's pluggable

`bandit-docker-eval` treats the benchmark as an **arena**:

- **Frozen / vendored**: `envs/`, `data/`, `core/`, `metrics/` — plus the
  interaction loop and Docker resource caps. These are the fair-comparison
  surface, and they're copied into this package at the contract's freeze
  point. Editing `bandit-lib` doesn't affect them.
- **Pluggable**: agents. Algorithms are *what* you're testing, not part of
  the arena. They live wherever you write them (`bandit-lib/agents/` or
  your own research repo) and register themselves via
  `bandit_docker_eval.register_agent`.

Practical consequences:

- You can freely edit `bandit-lib` without shifting your historical
  benchmark numbers — as long as you rerun the benchmark with the same
  agent build, the arena will behave identically.
- If you improve an algorithm and want the eval to pick it up, re-run with
  the new class registered. No source-level promotion into eval-pkg needed.
- The eval package is installable standalone: `pip install bandit-docker-eval`
  without `bandit-lib`. Users supply their own agents.
- Frozen contract images (v1, v1.1, …) can be rebuilt any time; the arena
  source they bake in is the vendored copy in this repo at that git SHA.

## Why this design

An alternative (and earlier) design was to copy the entire evaluation source
tree under `v1/`, `v1.1/`, … per contract. That amounted to ~1,500 lines of
duplication per version and — crucially — *did not actually freeze anything*,
because the frozen v1 code still imported live `bandit_lib.agents`,
`bandit_lib.envs`, etc. One agent change leaked into every "frozen" version.

The image-digest + package-vendoring approach fixes both:

- The **image** bakes in a complete dependency closure; the tag you pull is
  a pointer to an immutable blob store.
- The **package source** is self-contained; so even before freezing an
  image, an unfrozen `benchmark` run cannot be polluted by a commit landing
  in `bandit-lib/agents/`.

Source code in `bandit-lib` can evolve freely without breaking historical
numbers.
