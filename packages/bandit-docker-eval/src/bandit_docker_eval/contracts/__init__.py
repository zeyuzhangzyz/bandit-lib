"""Frozen evaluation contracts.

Each contract module exports ``BenchmarkConfig`` / ``DockerBenchmark`` /
``run_evaluation`` / ``run_benchmark`` that subclass the canonical
implementations, override the pinned defaults (image tag, Dockerfile,
output filename, metadata stamp), and otherwise reuse the shared runtime.

The true frozen artifact is the Docker image digest built from the matching
``Dockerfile.vX``; Python shells only orchestrate runs and annotate reports.
"""

from . import v1, v1_1

__all__ = ["v1", "v1_1"]
