"""
Metric trackers — Observer pattern for recording experiment metrics.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .types import ArmContext, StepResult


def selected_expected_reward(result: StepResult) -> float:
    """Return the selected arm's conditional mean when the env exposes it."""
    info = getattr(result, "info", {}) or {}
    for key in ("mean_reward", "expected_reward"):
        value = info.get(key)
        if value is not None:
            return float(value)
    return float(result.reward)


def instantaneous_pseudo_regret(result: StepResult) -> float:
    """Compute non-negative expected (pseudo-)regret for one interaction."""
    return max(0.0, float(result.opt_reward) - selected_expected_reward(result))


class BaseTracker(ABC):
    """Abstract tracker called after every step."""

    @property
    def name(self) -> str:
        """Short name used as dict key in results. Override in subclasses."""
        return self.__class__.__name__

    @abstractmethod
    def on_step(self, step: int, ctx: ArmContext, action: int, result: StepResult) -> None: ...

    @abstractmethod
    def get_results(self) -> Dict[str, Any]: ...

    def summary(self) -> Dict[str, Any]:
        """Alias for ``get_results()``."""
        return self.get_results()

    @abstractmethod
    def reset(self) -> None: ...


def checkpoint_rounds(total: int, points: int, spacing: str = "linear") -> np.ndarray:
    """Distinct rounds in ``1..total`` at which a compact tracker records.

    ``linear`` spaces ``points`` rounds evenly; ``log`` spaces them
    geometrically, which keeps the early part of a long run visible. The last
    round is always included.
    """
    total = int(total)
    points = max(1, min(int(points), total))
    if spacing == "linear":
        grid = np.linspace(total / points, total, points)
    elif spacing == "log":
        grid = np.geomspace(1, total, points)
    else:
        raise ValueError("spacing must be 'linear' or 'log'")
    rounds = np.unique(np.clip(np.round(grid).astype(np.int64), 1, total))
    if rounds[-1] != total:
        rounds = np.append(rounds, total)
    return rounds


class _CumulativeTracker(BaseTracker):
    """Shared logic of the regret and reward trackers.

    By default every per-step value is kept (``per_step_<key>``). With
    ``checkpoints`` (increasing 1-based counts of recorded steps) only a running
    sum is kept, plus its value at each checkpoint (``curve_rounds`` and
    ``curve_cumulative_<key>``), so memory no longer grows with the horizon.
    The running sum adds values in step order, so the recorded cumulative
    values equal the cumulative sum of the per-step values.
    """

    _key = ""

    def __init__(self, checkpoints: Optional[Sequence[int]] = None):
        self._checkpoints = (
            None if checkpoints is None else np.asarray(sorted(set(int(c) for c in checkpoints)))
        )
        self.reset()

    def _value(self, result) -> float:
        raise NotImplementedError

    def on_step(self, step, ctx, action, result):
        value = float(self._value(result))
        if self._checkpoints is None:
            self._per_step.append(value)
            return
        self._count += 1
        self._sum += value
        if self._next < len(self._checkpoints) and self._count == self._checkpoints[self._next]:
            self._curve_rounds.append(self._count)
            self._curve_values.append(self._sum)
            self._next += 1

    def get_results(self):
        key = self._key
        if self._checkpoints is None:
            arr = np.array(self._per_step)
            cum = float(np.sum(arr))
            return {
                f"per_step_{key}": arr.tolist(),
                f"cumulative_{key}": cum,
                f"avg_{key}": float(cum / len(arr)) if len(arr) else 0.0,
            }
        rounds = list(self._curve_rounds)
        values = list(self._curve_values)
        if self._count and (not rounds or rounds[-1] != self._count):
            rounds.append(self._count)
            values.append(self._sum)
        return {
            f"cumulative_{key}": float(self._sum),
            f"avg_{key}": float(self._sum / self._count) if self._count else 0.0,
            "curve_rounds": rounds,
            f"curve_cumulative_{key}": values,
        }

    def reset(self):
        self._per_step: List[float] = []
        self._count = 0
        self._sum = 0.0
        self._next = 0
        self._curve_rounds: List[int] = []
        self._curve_values: List[float] = []


class RegretTracker(_CumulativeTracker):
    """Tracks per-step and cumulative pseudo-regret."""

    name = "regret"
    _key = "regret"

    def _value(self, result) -> float:
        return instantaneous_pseudo_regret(result)


class RewardTracker(_CumulativeTracker):
    """Tracks per-step and cumulative rewards."""

    name = "reward"
    _key = "reward"

    def _value(self, result) -> float:
        return result.reward


class TimeTracker(BaseTracker):
    """Tracks wall-clock time per step."""

    name = "time"

    def __init__(self):
        self._start: float = 0.0
        self._total: float = 0.0

    def on_step(self, step, ctx, action, result):
        pass  # timing is done by the evaluator

    def get_results(self):
        return {"total_seconds": self._total}

    def set_total_time(self, t: float):
        self._total = t

    def reset(self):
        self._total = 0.0


class ClusterAccuracyTracker(BaseTracker):
    """Tracks how well the agent's inferred clusters match ground truth.

    Records three complementary, permutation-invariant scores every
    ``eval_interval`` steps:

    - ``accuracy``  — majority-vote label accuracy (legacy).
    - ``ari``       — Adjusted Rand Index (chance-corrected pair agreement).
    - ``f1``        — pair-counting F1.

    The agent reference may be supplied at construction (preferred) or via
    ``result.info["_agent_ref"]``.  The agent must expose
    ``get_cluster_labels()`` (clustering agents do via the adapter).
    """

    name = "cluster_accuracy"

    def __init__(self, true_labels: np.ndarray, agent=None, eval_interval: int = 100):
        self._true = np.asarray(true_labels)
        self._agent = agent
        self._interval = max(1, eval_interval)
        self._history: List[float] = []
        self._ari: List[float] = []
        self._f1: List[float] = []
        self._steps: List[int] = []

    def _agent_ref(self, result):
        return self._agent if self._agent is not None else result.info.get("_agent_ref")

    def on_step(self, step, ctx, action, result):
        if step % self._interval != 0:
            return
        agent = self._agent_ref(result)
        if agent is None or not hasattr(agent, "get_cluster_labels"):
            return
        pred = agent.get_cluster_labels()
        if pred is None:
            return
        self._record(step, np.asarray(pred))

    def _record(self, step, pred):
        from ..evaluation.statistics import adjusted_rand_index, pairwise_f1

        if pred.shape != self._true.shape:
            return
        self._history.append(self._cluster_accuracy(self._true, pred))
        self._ari.append(adjusted_rand_index(self._true, pred))
        self._f1.append(pairwise_f1(self._true, pred)["f1"])
        self._steps.append(int(step))

    @staticmethod
    def _cluster_accuracy(true, pred):
        """Compute clustering accuracy using majority voting."""
        from collections import Counter

        labels = set(pred.tolist())
        correct = 0
        for label in labels:
            mask = pred == label
            if mask.sum() == 0:
                continue
            true_labels = true[mask]
            most_common = Counter(true_labels.tolist()).most_common(1)[0][0]
            correct += (true_labels == most_common).sum()
        return correct / len(true) if len(true) > 0 else 0.0

    def get_results(self):
        result = {
            "cluster_accuracy_history": self._history,
            "ari_history": self._ari,
            "f1_history": self._f1,
            "eval_steps": self._steps,
            "final_accuracy": float(self._history[-1]) if self._history else None,
            "final_ari": float(self._ari[-1]) if self._ari else None,
            "final_f1": float(self._f1[-1]) if self._f1 else None,
        }
        if not self._history:
            result["unavailable_reason"] = "no_valid_cluster_labels_observed"
        return result

    def reset(self):
        self._history.clear()
        self._ari.clear()
        self._f1.clear()
        self._steps.clear()


# Registry of tracker names → classes
TRACKER_TABLE: Dict[str, type] = {
    "regret": RegretTracker,
    "reward": RewardTracker,
    "time": TimeTracker,
}


def _register_perspective_trackers():
    """Register perspective trackers if available (lazy to avoid circular imports)."""
    try:
        from ..evaluation.perspectives import (
            ColdStartTracker,
            DiversityTracker,
            FairnessTracker,
        )

        TRACKER_TABLE.setdefault("diversity", DiversityTracker)
        TRACKER_TABLE.setdefault("fairness", FairnessTracker)
        TRACKER_TABLE.setdefault("cold_start", ColdStartTracker)
    except ImportError:
        pass
