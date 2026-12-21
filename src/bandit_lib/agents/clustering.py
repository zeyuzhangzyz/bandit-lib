"""Clustering bandit agents."""

from typing import Any, Sequence, Tuple

import numpy as np

from ..agents.adapter import AgentAdapter
from ..agents.params import ParamSpec
from ..core.types import ArmContext
from .linear_batch import context_chunks, dense_feature_batch, grouped_ucb_actions


def _clustered_frozen_actions(
    agent: AgentAdapter,
    contexts: Sequence[ArmContext],
    *,
    sqrt_width: bool,
) -> Tuple[int, ...]:
    """Reuse one posterior factorization per cluster for a frozen decision batch."""
    values = tuple(contexts)
    if len(values) < 2:
        return tuple(agent.select_arm(context) for context in values)
    inner = agent._inner
    cache = {}
    output = []
    for chunk in context_chunks(values):
        features = dense_feature_batch(
            chunk,
            dim=agent.dim,
            n_arms=agent.n_arms,
            require_all_actions=True,
        )
        if features is None:
            output.extend(agent.select_arm(context) for context in chunk)
            continue
        user_ids = np.asarray(
            [0 if context.user_id is None else int(context.user_id) for context in chunk],
            dtype=np.int64,
        )
        cluster_ids = inner._user_cluster[user_ids]
        unique_cluster_ids, posterior_indices = np.unique(
            cluster_ids,
            return_inverse=True,
        )
        theta_by_cluster = []
        inverse_by_cluster = []
        for cid_value in unique_cluster_ids:
            cid = int(cid_value)
            posterior = cache.get(cid)
            if posterior is None:
                precision = (
                    np.eye(agent.dim) * inner._reg
                    + inner._V_prior
                    + inner._cluster_V[cid]
                )
                inverse = np.linalg.inv(precision)
                theta = inverse @ (inner._b_prior + inner._cluster_b[cid])
                posterior = (theta, inverse)
                cache[cid] = posterior
            theta, inverse = posterior
            theta_by_cluster.append(theta)
            inverse_by_cluster.append(inverse)
        actions = grouped_ucb_actions(
            features,
            posterior_indices,
            np.stack(theta_by_cluster),
            np.stack(inverse_by_cluster),
            inner._alpha,
            sqrt_width=sqrt_width,
        )
        output.extend(actions.tolist())
    return tuple(int(action) for action in output)


class OracleClusterAgent(AgentAdapter):
    """Oracle baseline: cluster-pooled LinUCB using true clusters (upper bound).

    Receives ground-truth labels via ``set_ground_truth`` (the experiment
    runner injects them automatically from envs exposing ``get_ground_truth``).
    Pair with ``linucb_ind`` (no-collaboration lower bound) to bracket the
    performance of real clustering algorithms.
    """

    PARAMS = (
        ParamSpec("alpha", 0.5, float, "Bandit exploration coefficient."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.oracle_cluster_agent import OracleClusterAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class _LocalCertification(AgentAdapter):
    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("coefficient", 0.5, float, "Empirical radius coefficient C."),
        ParamSpec("lambda_proxy", 0.05, float, "Diversity input, e.g. 1/(2d) on the unit sphere."),
        ParamSpec("noise_bound", 1.0, float, "Noise scale R in the empirical radius."),
        ParamSpec("norm_bound", 1.0, float, "Parameter norm bound S."),
    )
    uniform = phase = pairwise = False

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        from ._impl.lc_club_agent import LCCLUBAgent

        if "n_tasks" in kw:
            tasks = kw.pop("n_tasks")
            if kw.setdefault("n_users", tasks) != tasks:
                raise ValueError("n_tasks and n_users must agree")
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        self._inner = LCCLUBAgent(
            n_arms, dim, uniform=self.uniform, phase=self.phase, pairwise=self.pairwise, **params
        )


class LCCLUBLAgent(_LocalCertification):
    """LC-CLUB-L with private LinUCB before certification."""

    PARAMS = _LocalCertification.PARAMS + (
        ParamSpec("gap", None, float, "Required positive lower bound on cluster separation."),
    )


class LCCLUBLPairwiseAgent(LCCLUBLAgent):
    """LC-CLUB-L with pairwise provisional pools before certification (Appendix C.7)."""

    pairwise = True


class LCCLUBUAgent(LCCLUBLAgent):
    """LC-CLUB-U with uniform exploration before certification."""

    uniform = True


class PhaseLCCLUBLAgent(_LocalCertification):
    """Phase-LC-CLUB-L with no gap input and stage growth factor 8."""

    phase = True


class CLUBAgent(AgentAdapter):
    """CLUB: clustering of bandits."""

    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("alpha", 0.5, float, "Bandit exploration coefficient."),
        ParamSpec("alpha_cluster", 1.75, float, "Cluster split threshold."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec("check_interval", 1, int, "How often to prune the user graph."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width alpha*sqrt(x'M^-1x) (True, as in the papers) or "
            "alpha*x'M^-1x (False, as in the released UniCLUB code).",
        ),
        ParamSpec(
            "normalize_theta",
            False,
            bool,
            "Compare unit-normalised estimates in the edge test (released UniCLUB code).",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.club_agent import CLUBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        return _clustered_frozen_actions(self, contexts, sqrt_width=self._inner._sqrt_width)


class SCLUBAgent(AgentAdapter):
    """SCLUB: set-based clustering bandit."""

    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("alpha", 0.5, float, "Bandit exploration coefficient."),
        ParamSpec("alpha_cluster", 1.75, float, "Cluster split threshold."),
        ParamSpec("alpha_prob", 1.75, float, "Probability consistency threshold."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec("phase_cardinality", 2, int, "Phase size multiplier."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width alpha*sqrt(x'M^-1x) (True, as in the papers) or "
            "alpha*x'M^-1x (False, as in the released UniCLUB code).",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.sclub_agent import SCLUBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        return _clustered_frozen_actions(self, contexts, sqrt_width=self._inner._sqrt_width)


class SCLUBFastAgent(AgentAdapter):
    """SCLUB with incremental posterior linear algebra.

    Same decisions as ``sclub``; only the numerical update path differs:
    user/cluster posteriors use Sherman--Morrison between structural
    Split/Merge events.
    """

    PARAMS = SCLUBAgent.PARAMS

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        params["incremental_linear_algebra"] = True
        super().__init__(n_arms, dim, **params)
        from ._impl.sclub_agent import SCLUBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        return _clustered_frozen_actions(self, contexts, sqrt_width=self._inner._sqrt_width)


class COFIBAAgent(AgentAdapter):
    """COFIBA: collaborative filtering bandits."""

    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("total_items", 200, int, "Total item pool size."),
        ParamSpec("alpha", 0.5, float, "Bandit exploration coefficient."),
        ParamSpec("alpha_cluster", 1.75, float, "Cluster split threshold."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec("check_interval", 1, int, "Update the user/item graphs every this many rounds."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.cofiba_agent import COFIBAAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class UniCornAgent(AgentAdapter):
    """UniCorn: CLUB variant with a switch-to-exploitation rule."""

    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("alpha", 0.5, float, "Bandit exploration coefficient."),
        ParamSpec("alpha_cluster", 1.75, float, "Cluster split threshold."),
        ParamSpec("distances", 5.0, float, "Switch threshold scale."),
        ParamSpec("alpha_unicorn", 1.4, float, "Exploration-to-exploitation switch strength."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec("check_interval", 1, int, "How often to prune the user graph."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width alpha*sqrt(x'M^-1x) (True, as in the papers) or "
            "alpha*x'M^-1x (False, as in the released UniCLUB code).",
        ),
        ParamSpec(
            "normalize_theta",
            False,
            bool,
            "Compare unit-normalised estimates in the edge test (released UniCLUB code).",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.unicorn_agent import UniCornAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class UniSCornAgent(AgentAdapter):
    """UniSCorn: SCLUB variant with a switch-to-exploitation rule."""

    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("alpha", 0.5, float, "Bandit exploration coefficient."),
        ParamSpec("alpha_cluster", 1.75, float, "Cluster split threshold."),
        ParamSpec("alpha_prob", 1.75, float, "Probability consistency threshold."),
        ParamSpec("distances", 5.0, float, "Switch threshold scale."),
        ParamSpec("alpha_uniscorn", 1.3, float, "Exploration-to-exploitation switch strength."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec("phase_cardinality", 2, int, "Phase size multiplier."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width alpha*sqrt(x'M^-1x) (True, as in the papers) or "
            "alpha*x'M^-1x (False, as in the released UniCLUB code).",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.uniscorn_agent import UniSCornAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class LOCBAgent(AgentAdapter):
    """LOCB: local overlapping clustering of bandits."""

    PARAMS = (
        ParamSpec("n_users", 50, int, "Number of users."),
        ParamSpec("num_seeds", 20, int, "Seed users for overlapping clusters."),
        ParamSpec("alpha", 0.5, float, "Unused; the width scale is beta(N, t)."),
        ParamSpec("gamma", 0.2, float, "Cluster expansion threshold."),
        ParamSpec("delta", 0.1, float, "Cluster confidence threshold."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec("detect_cluster", False, bool, "Enable online cluster detection."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width beta*sqrt(x'S^-1x) (True) or beta*x'S^-1x (False, released LOCB code).",
        ),
        ParamSpec(
            "released_code",
            False,
            bool,
            "Reproduce the released LOCB code: stale cluster inverses, own model "
            "from round 40,000, arm 0 in round 1.",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.locb_agent import LOCBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)
