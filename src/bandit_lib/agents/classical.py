"""Classical (non-clustering, non-neural) bandit agents."""

from typing import Any, Callable, Dict, Hashable, Iterable, Sequence, Tuple

import numpy as np

from ..agents.adapter import AgentAdapter
from ..agents.params import ParamSpec
from ..core.types import ArmContext, Decision, PendingDecision
from .linear_batch import (
    context_chunks,
    dense_feature_batch,
    disjoint_ucb_actions,
    posterior_after_batch,
    rowwise_ucb_actions,
    selected_feature_batch,
    shared_ucb_actions,
    single_disjoint_ucb_action,
    single_ucb_action,
)


class _PendingLinearPlanner:
    """Batch-local covariance state that never contains unreleased rewards."""

    def __init__(self) -> None:
        self._pending: Dict[Hashable, Tuple[Hashable, np.ndarray]] = {}
        self._pending_by_key: Dict[Hashable, Dict[Hashable, np.ndarray]] = {}
        self._inverse: Dict[Hashable, np.ndarray] = {}

    def inverse(self, key: Hashable) -> Any:
        return self._inverse.get(key)

    def commit(
        self,
        decisions: Iterable[PendingDecision],
        *,
        key_for: Callable[[PendingDecision], Hashable],
        observed_inverse: Callable[[Hashable], np.ndarray],
    ) -> None:
        for item in decisions:
            event_id = item.occurrence.event_id
            if event_id in self._pending:
                raise ValueError(f"pending event id already recorded: {event_id!r}")
            key = key_for(item)
            features = np.asarray(item.context.features, dtype=np.float64)
            x = np.asarray(features[item.decision.action], dtype=np.float64).copy()
            inverse = self._inverse.get(key)
            if inverse is None:
                inverse = np.asarray(observed_inverse(key), dtype=np.float64).copy()
            inverse_x = inverse @ x
            denom = 1.0 + float(x @ inverse_x)
            if not np.isfinite(denom) or denom <= 0.0:
                raise ValueError("pending planning covariance is not positive definite")
            self._inverse[key] = inverse - np.outer(inverse_x, inverse_x) / denom
            self._pending[event_id] = (key, x)
            self._pending_by_key.setdefault(key, {})[event_id] = x

    def resolve(
        self,
        event_ids: Sequence[Hashable],
        *,
        observed_inverse: Callable[[Hashable], np.ndarray],
        observed: bool = False,
    ) -> None:
        values = tuple(event_ids)
        if len(set(values)) != len(values):
            raise ValueError("pending event ids must be unique")
        missing = [event_id for event_id in values if event_id not in self._pending]
        if missing:
            raise ValueError(f"unknown pending event id: {missing[0]!r}")

        removed: Dict[Hashable, list[np.ndarray]] = {}
        for event_id in values:
            key, x = self._pending.pop(event_id)
            del self._pending_by_key[key][event_id]
            removed.setdefault(key, []).append(x)

        for key, xs in removed.items():
            remaining = self._pending_by_key[key]
            if not remaining:
                del self._pending_by_key[key]
                self._inverse.pop(key, None)
                continue

            # Once feedback has updated the observed covariance, moving x from
            # pending to observed leaves the total planning covariance unchanged.
            if observed:
                continue

            inverse = self._inverse[key]
            valid = True
            for x in xs:
                inverse_x = inverse @ x
                denom = 1.0 - float(x @ inverse_x)
                if not np.isfinite(denom) or denom <= np.finfo(np.float64).eps:
                    valid = False
                    break
                inverse = inverse + np.outer(inverse_x, inverse_x) / denom
            if valid:
                self._inverse[key] = (inverse + inverse.T) * 0.5
                continue

            # Numerical fallback; the common path above is O(released * d^2).
            base_inverse = np.asarray(observed_inverse(key), dtype=np.float64)
            covariance = np.linalg.inv(base_inverse)
            for x in remaining.values():
                covariance += np.outer(x, x)
            self._inverse[key] = np.linalg.inv(covariance)

    def clear(self) -> None:
        self._pending.clear()
        self._pending_by_key.clear()
        self._inverse.clear()

    @property
    def pending_count(self) -> int:
        return len(self._pending)


class LinUCBAgent(AgentAdapter):
    """LinUCB with disjoint models per arm."""

    PARAMS = (
        ParamSpec("alpha", 1.0, float, "Exploration coefficient."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.linucb_agent import LinUCBAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)
        self._pending_planner = _PendingLinearPlanner()

    def select_arm(self, ctx: ArmContext) -> int:
        inner = self._inner
        features = np.asarray(ctx.features, dtype=np.float64)
        arms = inner._resolve_context_actions(
            features,
            ctx.meta.get("available_actions"),
        )
        observed_inverses = inner._A_inv[arms]
        theta = np.einsum("ade,ae->ad", observed_inverses, inner._b[arms])
        if self._pending_planner.pending_count:
            bonus_inverses = np.stack(
                [
                    observed_inverse
                    if (planning_inverse := self._pending_planner.inverse(int(arm)))
                    is None
                    else planning_inverse
                    for arm, observed_inverse in zip(arms, observed_inverses)
                ]
            )
        else:
            bonus_inverses = observed_inverses
        return single_disjoint_ucb_action(
            features,
            arms,
            theta,
            bonus_inverses,
            inner.alpha,
        )

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        values = tuple(contexts)
        if len(values) < 2:
            return tuple(self.select_arm(context) for context in values)
        inner = self._inner
        theta = np.einsum("ade,ae->ad", inner._A_inv, inner._b, optimize=True)
        if self._pending_planner.pending_count:
            values_by_arm = []
            for arm in range(self.n_arms):
                planning_inverse = self._pending_planner.inverse(arm)
                values_by_arm.append(
                    inner._A_inv[arm]
                    if planning_inverse is None
                    else planning_inverse
                )
            bonus_inverses = np.stack(values_by_arm)
        else:
            bonus_inverses = inner._A_inv
        output = []
        for chunk in context_chunks(values):
            features = dense_feature_batch(
                chunk,
                dim=self.dim,
                n_arms=self.n_arms,
                require_all_actions=True,
            )
            if features is None:
                output.extend(self.select_arm(context) for context in chunk)
                continue
            output.extend(
                disjoint_ucb_actions(
                    features, theta, bonus_inverses, inner.alpha
                ).tolist()
            )
        return tuple(int(action) for action in output)

    def update_batch(self, samples: Iterable[Tuple[ArmContext, int, float]]) -> None:
        values = tuple(samples)
        if len(values) < 2:
            for context, action, reward in values:
                self.update(context, action, reward)
            return
        packed = selected_feature_batch(values, self.dim)
        if packed is None:
            for context, action, reward in values:
                self.update(context, action, reward)
            return
        features, rewards = packed
        actions = np.asarray([int(action) for _, action, _ in values], dtype=np.int64)
        inner = self._inner
        for arm in np.unique(actions):
            mask = actions == arm
            arm_features = features[mask]
            inner._A_inv[arm] = posterior_after_batch(
                inner._A_inv[arm], arm_features
            )
            inner._b[arm] += arm_features.T @ rewards[mask]
            inner._theta[arm] = inner._A_inv[arm] @ inner._b[arm]

    def record_pending_decisions(self, decisions: Iterable[PendingDecision]) -> None:
        self._pending_planner.commit(
            decisions,
            key_for=lambda item: item.decision.action,
            observed_inverse=lambda arm: self._inner._A_inv[int(arm)],
        )

    def resolve_pending_decisions(
        self, event_ids: Sequence[Hashable], *, observed: bool = False
    ) -> None:
        self._pending_planner.resolve(
            event_ids,
            observed_inverse=lambda arm: self._inner._A_inv[int(arm)],
            observed=observed,
        )

    def reset(self) -> None:
        super().reset()
        self._pending_planner.clear()


class LinUCBGlobalAgent(AgentAdapter):
    """LinUCB-global: a single shared linear model across users and arms."""

    PARAMS = (
        ParamSpec("alpha", 1.0, float, "Exploration coefficient."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width alpha*sqrt(x'A^-1x) (True, as in the papers) or "
            "alpha*x'A^-1x (False, as in the released UniCLUB/LOCB code).",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.linucb_global_agent import LinUCBGlobalAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)
        self._pending_planner = _PendingLinearPlanner()

    def select_arm(self, ctx: ArmContext) -> int:
        inner = self._inner
        features = np.asarray(ctx.features, dtype=np.float64)
        arms = inner._resolve_context_actions(
            features,
            ctx.meta.get("available_actions"),
        )
        observed_inverse = inner._A_inv
        planning_inverse = self._pending_planner.inverse(0)
        bonus_inverse = observed_inverse if planning_inverse is None else planning_inverse
        theta = observed_inverse @ inner._b
        return single_ucb_action(
            features,
            arms,
            theta,
            bonus_inverse,
            inner.alpha,
            sqrt_width=inner.sqrt_width,
        )

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        values = tuple(contexts)
        if len(values) < 2:
            return tuple(self.select_arm(context) for context in values)
        inner = self._inner
        observed_inverse = inner._A_inv
        planning_inverse = self._pending_planner.inverse(0)
        bonus_inverse = (
            observed_inverse if planning_inverse is None else planning_inverse
        )
        theta = observed_inverse @ inner._b
        output = []
        for chunk in context_chunks(values):
            features = dense_feature_batch(
                chunk,
                dim=self.dim,
                n_arms=self.n_arms,
                require_all_actions=True,
            )
            if features is None:
                output.extend(self.select_arm(context) for context in chunk)
                continue
            output.extend(
                shared_ucb_actions(
                    features, theta, bonus_inverse, inner.alpha, sqrt_width=inner.sqrt_width
                ).tolist()
            )
        return tuple(int(action) for action in output)

    def update_batch(self, samples: Iterable[Tuple[ArmContext, int, float]]) -> None:
        values = tuple(samples)
        if len(values) < 2:
            for context, action, reward in values:
                self.update(context, action, reward)
            return
        packed = selected_feature_batch(values, self.dim)
        if packed is None:
            for context, action, reward in values:
                self.update(context, action, reward)
            return
        features, rewards = packed
        inner = self._inner
        inner._A_inv = posterior_after_batch(inner._A_inv, features)
        inner._b += features.T @ rewards

    def record_pending_decisions(self, decisions: Iterable[PendingDecision]) -> None:
        self._pending_planner.commit(
            decisions,
            key_for=lambda item: 0,
            observed_inverse=lambda key: self._inner._A_inv,
        )

    def resolve_pending_decisions(
        self, event_ids: Sequence[Hashable], *, observed: bool = False
    ) -> None:
        self._pending_planner.resolve(
            event_ids,
            observed_inverse=lambda key: self._inner._A_inv,
            observed=observed,
        )

    def reset(self) -> None:
        super().reset()
        self._pending_planner.clear()


class GreedyGlobalAgent(AgentAdapter):
    """Greedy-global: shared linear model with no exploration bonus."""

    PARAMS = (
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        params.pop("alpha", None)
        super().__init__(n_arms, dim, **params)
        from ._impl.linucb_global_agent import LinUCBGlobalAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, alpha=0.0, **params)


class LinUCBIndAgent(AgentAdapter):
    """LinUCB-ind: one linear model per user, shared across arms."""

    PARAMS = (
        ParamSpec("n_users", 0, int, "Number of users (0 = grow on demand)."),
        ParamSpec("alpha", 1.0, float, "Exploration coefficient."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
        ParamSpec(
            "sqrt_width",
            True,
            bool,
            "UCB width alpha*sqrt(x'A^-1x) (True, as in the papers) or "
            "alpha*x'A^-1x (False, as in the released UniCLUB/LOCB code).",
        ),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.linucb_ind_agent import LinUCBIndAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)
        self._pending_planner = _PendingLinearPlanner()

    @staticmethod
    def _user_id(ctx: ArmContext) -> int:
        if ctx.user_id is None:
            raise ValueError("LinUCB-ind requires user_id in the context.")
        return int(ctx.user_id)

    def select_arm(self, ctx: ArmContext) -> int:
        uid = self._user_id(ctx)
        inner = self._inner
        inner._ensure_user(uid)
        features = np.asarray(ctx.features, dtype=np.float64)
        arms = inner._resolve_context_actions(
            features,
            ctx.meta.get("available_actions"),
        )
        observed_inverse = inner._A_inv[uid]
        planning_inverse = self._pending_planner.inverse(uid)
        bonus_inverse = observed_inverse if planning_inverse is None else planning_inverse
        theta = observed_inverse @ inner._b[uid]
        return single_ucb_action(
            features,
            arms,
            theta,
            bonus_inverse,
            inner.alpha,
            sqrt_width=inner.sqrt_width,
        )

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        values = tuple(contexts)
        if len(values) < 2:
            return tuple(self.select_arm(context) for context in values)
        output = []
        inner = self._inner
        for chunk in context_chunks(values):
            features = dense_feature_batch(
                chunk,
                dim=self.dim,
                n_arms=self.n_arms,
                require_all_actions=True,
            )
            if features is None:
                output.extend(self.select_arm(context) for context in chunk)
                continue
            user_ids = np.asarray(
                [self._user_id(context) for context in chunk], dtype=np.int64
            )
            unique_users, user_rows = np.unique(user_ids, return_inverse=True)
            for uid in unique_users:
                inner._ensure_user(int(uid))
            unique_observed = np.stack(
                [inner._A_inv[int(uid)] for uid in unique_users]
            )
            observed_inverses = unique_observed[user_rows]
            if self._pending_planner.pending_count:
                unique_bonus = []
                for row, uid in enumerate(unique_users):
                    planning_inverse = self._pending_planner.inverse(int(uid))
                    unique_bonus.append(
                        unique_observed[row]
                        if planning_inverse is None
                        else planning_inverse
                    )
                bonus_inverses = np.stack(unique_bonus)[user_rows]
            else:
                bonus_inverses = observed_inverses
            unique_b = np.stack([inner._b[int(uid)] for uid in unique_users])
            unique_theta = np.einsum(
                "ude,ue->ud", unique_observed, unique_b, optimize=True
            )
            theta = unique_theta[user_rows]
            output.extend(
                rowwise_ucb_actions(
                    features, theta, bonus_inverses, inner.alpha, sqrt_width=inner.sqrt_width
                ).tolist()
            )
        return tuple(int(action) for action in output)

    def update_batch(self, samples: Iterable[Tuple[ArmContext, int, float]]) -> None:
        values = tuple(samples)
        if len(values) < 2:
            for context, action, reward in values:
                self.update(context, action, reward)
            return
        user_ids = np.asarray([self._user_id(context) for context, _, _ in values])
        for uid in np.unique(user_ids):
            self._inner._ensure_user(int(uid))
        packed = selected_feature_batch(values, self.dim)
        if packed is None:
            for context, action, reward in values:
                self.update(context, action, reward)
            return
        features, rewards = packed
        inner = self._inner
        for uid in np.unique(user_ids):
            key = int(uid)
            mask = user_ids == uid
            user_features = features[mask]
            inner._A_inv[key] = posterior_after_batch(
                inner._A_inv[key], user_features
            )
            inner._b[key] += user_features.T @ rewards[mask]

    def record_pending_decisions(self, decisions: Iterable[PendingDecision]) -> None:
        values = tuple(decisions)
        for item in values:
            uid = self._user_id(item.context)
            self._inner._ensure_user(uid)
        self._pending_planner.commit(
            values,
            key_for=lambda item: self._user_id(item.context),
            observed_inverse=lambda uid: self._inner._A_inv[int(uid)],
        )

    def resolve_pending_decisions(
        self, event_ids: Sequence[Hashable], *, observed: bool = False
    ) -> None:
        self._pending_planner.resolve(
            event_ids,
            observed_inverse=lambda uid: self._inner._A_inv[int(uid)],
            observed=observed,
        )

    def reset(self) -> None:
        super().reset()
        self._pending_planner.clear()


class GreedyInputAgent(AgentAdapter):
    """Greedy-input: one linear model per input/user with no sharing."""

    PARAMS = (
        ParamSpec("n_users", 0, int, "Number of users (0 = grow on demand)."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        params.pop("alpha", None)
        super().__init__(n_arms, dim, **params)
        from ._impl.linucb_ind_agent import LinUCBIndAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, alpha=0.0, **params)


class UCB1Agent(AgentAdapter):
    """Classic UCB1 (context-free)."""

    PARAMS = (ParamSpec("c", 2.0, float, "Upper-confidence exploration strength."),)

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.ucb1_agent import UCB1Agent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)


class EpsilonGreedyAgent(AgentAdapter):
    """Epsilon-greedy with a linear value estimator."""

    PARAMS = (ParamSpec("epsilon", 0.1, float, "Probability of random exploration."),)

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.egreedy_agent import EpsilonGreedyAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)

    def select_decision(self, ctx: ArmContext) -> Decision:
        kwargs = dict(ctx.meta)
        if ctx.user_id is not None:
            kwargs["user_id"] = ctx.user_id
        action, probabilities = self._inner.select_action_with_probabilities(
            ctx.features,
            **kwargs,
        )
        return Decision(action=action, probabilities=probabilities)


class ThompsonSamplingAgent(AgentAdapter):
    """Bayesian linear Thompson Sampling."""

    PARAMS = (
        ParamSpec("v", 1.0, float, "Posterior sampling scale."),
        ParamSpec("reg", 1.0, float, "Ridge regularization."),
    )

    def __init__(self, n_arms: int, dim: int, **kw: Any):
        params = self.resolve_params(**kw)
        super().__init__(n_arms, dim, **params)
        from ._impl.thompson_agent import ThompsonSamplingAgent as _Impl

        self._inner = _Impl(n_arms=n_arms, dim=dim, **params)
