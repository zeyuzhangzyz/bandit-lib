# bandit-docker-eval image (current contract)
#
# Build context is the repo root (siblings: src/, docker/, pyproject.toml).
# The image is self-contained: envs/data/metrics are vendored inside the
# bandit_docker_eval package; agents, datasets, arrivals, and participation
# models are pluggable at runtime via module imports.
#
# Build:
#   docker build -t bandit-eval -f docker/Dockerfile .
#
# Run (synthetic — no external data needed):
#   docker run --rm -v ./results:/results bandit-eval \
#       --dataset synthetic --agents linucb ucb1 --steps 5000
#
# Register a custom agent by importing a module that calls
# ``register_agent(...)`` at import time:
#   docker run --rm -v ./results:/results bandit-eval \
#       --dataset synthetic --agents my_agent --agent-module my_pkg.agents
#
# Custom datasets follow the same pattern with ``register_dataset(...)`` and
# ``--dataset-module my_pkg.datasets``.
#
# The default image pip-installs ``bandit-lib`` so the classical / clustering /
# neural baselines auto-register on startup. Drop that line if you only want
# user-supplied algorithms.

# ── Stage 1: Builder ────────────────────────────────────────────────
ARG PYTHON_BASE_IMAGE=python:3.11-slim
FROM ${PYTHON_BASE_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.6.17 /uv /uvx /bin/
ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
WORKDIR /build/repo

COPY pyproject.toml README.md /build/repo/
COPY src /build/repo/src

# Install the independently publishable package into a fresh venv.  The source
# checkout is also a uv workspace member, so ignore that local-only source map
# when building from this package's standalone Docker context.
RUN uv venv /build/repo/.venv \
    && uv pip install --no-sources --python /build/repo/.venv/bin/python /build/repo

# Optional: install bandit-lib for its baseline agent bundle. They auto-register
# on ``import bandit_docker_eval`` via the registry's auto-loader.
RUN uv pip install --python /build/repo/.venv/bin/python bandit-lib || \
    echo "[build] bandit-lib not available on index — image ships without baselines"

# ── Stage 2: Runtime ─────────────────────────────────────────────────
FROM ${PYTHON_BASE_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY --from=builder /build/repo/.venv /app/.venv

# Optional: preprocessed benchmark data mounted at /data or baked at build time.
COPY data/processed/ /app/benchmark_data/

RUN useradd -m -u 1000 bandit && \
    mkdir -p /data /results /logs && \
    chown -R bandit:bandit /app /data /results /logs
COPY docker/entrypoint.py /app/entrypoint.py
USER bandit
ENTRYPOINT ["python", "/app/entrypoint.py"]

# ── Stage 3: GPU variant ─────────────────────────────────────────────
FROM runtime AS gpu
USER root
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121
USER bandit
