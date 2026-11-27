"""Local-mode benchmark evaluation.

Thin re-export so ``run_evaluation`` has the same import path whether the user
thinks of it as the docker entrypoint or as a local smoke test. The underlying
code lives in :mod:`bandit_docker_eval.runtime`.
"""

from .runtime import run_evaluation

__all__ = ["run_evaluation"]
