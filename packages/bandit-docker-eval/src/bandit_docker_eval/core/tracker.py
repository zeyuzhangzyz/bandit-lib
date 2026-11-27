"""
Metric trackers — Observer pattern for recording experiment metrics.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np

from .protocol import ProtocolStreamDigest
from .types import ArmContext, StepResult


def selected_expected_reward(result: StepResult) -> float:
    """Return the selected arm's conditional mean when the env exposes it.

    Stochastic environments report the sampled outcome as ``reward`` and the
    corresponding arm mean as ``info.mean_reward`` or
    ``info.expected_reward``.  Pseudo-regret must use the latter; deterministic
    and third-party environments can omit both fields and fall back to their
    observed reward.
    """
    info = getattr(result, "info", {}) or {}
    for key in ("mean_reward", "expected_reward"):
        value = info.get(key)
        if value is not None:
            return float(value)
    return float(result.reward)


def instantaneous_pseudo_regret(result: StepResult) -> float:
    """Compute non-negative pseudo-regret for one interaction."""
    return max(0.0, float(result.opt_reward) - selected_expected_reward(result))


class BaseTracker(ABC):
    """Abstract tracker called after every step."""

    @property
    def name(self) -> str:
        """Short name used as dict key in results. Override in subclasses."""
        return self.__class__.__name__

    def on_observation(self, step: int, ctx: ArmContext) -> None:
        """Optional pre-action hook for immutable protocol observations."""

    @abstractmethod
    def on_step(self, step: int, ctx: ArmContext, action: int, result: StepResult) -> None: ...

    @abstractmethod
    def get_results(self) -> Dict[str, Any]: ...

    def summary(self) -> Dict[str, Any]:
        """Alias for ``get_results()``."""
        return self.get_results()

    @abstractmethod
    def reset(self) -> None: ...


class RegretTracker(BaseTracker):
    """Tracks per-step and cumulative regret."""

    name = "regret"

    def __init__(self):
        self._per_step: List[float] = []

    def on_step(self, step, ctx, action, result):
        self._per_step.append(instantaneous_pseudo_regret(result))

    def get_results(self):
        arr = np.array(self._per_step)
        cum = float(np.sum(arr))
        return {
            "per_step_regret": arr.tolist(),
            "cumulative_regret": cum,
            "avg_regret": float(cum / len(arr)) if len(arr) else 0.0,
        }

    def reset(self):
        self._per_step.clear()


class RewardTracker(BaseTracker):
    """Tracks per-step rewards."""

    name = "reward"

    def __init__(self):
        self._rewards: List[float] = []

    def on_step(self, step, ctx, action, result):
        self._rewards.append(result.reward)

    def get_results(self):
        arr = np.array(self._rewards)
        cum = float(np.sum(arr))
        return {
            "per_step_reward": arr.tolist(),
            "cumulative_reward": cum,
            "avg_reward": float(np.mean(arr)) if len(arr) else 0.0,
        }

    def reset(self):
        self._rewards.clear()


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


class ProtocolStreamTracker(BaseTracker):
    """Fingerprint the pre-action arrival and candidate stream.

    Actions and rewards are deliberately excluded so independently evaluated
    agents can prove that they saw the same exogenous protocol stream.
    """

    name = "protocol_stream"

    def __init__(self):
        self._digest = ProtocolStreamDigest()

    def on_step(self, step, ctx, action, result):
        del step, ctx, action, result

    def on_observation(self, step, ctx):
        del step
        self._digest.observe(ctx)

    def get_results(self):
        return self._digest.summary()

    def reset(self):
        self._digest.reset()


def _cluster_pair_counts(true, pred):
    """Pair-counting (TP, FP, FN, TN) via an O(N) contingency table."""
    true = np.asarray(true)
    pred = np.asarray(pred)
    n = len(true)
    total_pairs = n * (n - 1) // 2
    _, t_idx = np.unique(true, return_inverse=True)
    _, p_idx = np.unique(pred, return_inverse=True)
    cont = np.zeros((t_idx.max() + 1, p_idx.max() + 1), dtype=np.int64)
    np.add.at(cont, (t_idx, p_idx), 1)
    comb2 = lambda x: x * (x - 1) // 2  # noqa: E731
    tp = int(np.sum(comb2(cont)))
    sum_true = int(np.sum(comb2(cont.sum(axis=1))))
    sum_pred = int(np.sum(comb2(cont.sum(axis=0))))
    return tp, sum_pred - tp, sum_true - tp, total_pairs - sum_true - sum_pred + tp


def adjusted_rand_index(true, pred) -> float:
    """Adjusted Rand Index (equivalent to sklearn.adjusted_rand_score)."""
    tp, fp, fn, tn = _cluster_pair_counts(true, pred)
    n_pairs = tp + fp + fn + tn
    if n_pairs == 0:
        return 1.0
    sum_true, sum_pred = tp + fn, tp + fp
    expected = (sum_true * sum_pred) / n_pairs
    denom = 0.5 * (sum_true + sum_pred) - expected
    return 1.0 if denom == 0 else float((tp - expected) / denom)


def cluster_pairwise_f1(true, pred) -> float:
    """Pair-counting F1 for a clustering."""
    tp, fp, fn, _ = _cluster_pair_counts(true, pred)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


class ClusterAccuracyTracker(BaseTracker):
    """Tracks how well the agent's inferred clusters match ground truth.

    Records majority-vote accuracy plus permutation-invariant ARI and
    pairwise-F1 every ``eval_interval`` steps.  The agent reference is taken
    from the constructor (preferred) or ``result.info["_agent_ref"]``; the
    agent must expose ``get_cluster_labels()``.
    """

    name = "cluster_accuracy"

    def __init__(self, true_labels: np.ndarray, agent=None, eval_interval: int = 100):
        self._true = np.asarray(true_labels)
        self._agent = agent
        self._interval = max(1, eval_interval)
        self._history: List[float] = []
        self._ari: List[float] = []
        self._f1: List[float] = []

    def on_step(self, step, ctx, action, result):
        if step % self._interval != 0:
            return
        agent = self._agent if self._agent is not None else result.info.get("_agent_ref")
        if agent is None or not hasattr(agent, "get_cluster_labels"):
            return
        pred = agent.get_cluster_labels()
        if pred is None:
            return
        pred = np.asarray(pred)
        if pred.shape != self._true.shape:
            return
        self._history.append(self._cluster_accuracy(self._true, pred))
        self._ari.append(adjusted_rand_index(self._true, pred))
        self._f1.append(cluster_pairwise_f1(self._true, pred))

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


# Registry of tracker names → classes
TRACKER_TABLE: Dict[str, type] = {
    "regret": RegretTracker,
    "reward": RewardTracker,
    "time": TimeTracker,
}


def _register_perspective_trackers():
    """Register perspective trackers if available (lazy to avoid circular imports)."""
    try:
        from ..metrics.perspectives import (
            ColdStartTracker,
            DiversityTracker,
            FairnessTracker,
        )

        TRACKER_TABLE.setdefault("diversity", DiversityTracker)
        TRACKER_TABLE.setdefault("fairness", FairnessTracker)
        TRACKER_TABLE.setdefault("cold_start", ColdStartTracker)
    except ImportError:
        pass
