"""
SCLUB agent — Set-based CLUstering of Bandits — self-contained.

Phase-based split-then-merge strategy for user clustering.

Reference:
    Li, Chen, Li and Leung, "Improved Algorithm on Online Clustering of
    Bandits", IJCAI 2019. The split/merge logic follows the SCLUB copy released
    with UniCLUB (Li et al., ICLR 2025), which normalises estimates before the
    tests. ``sqrt_width=False`` gives that code's quadratic UCB width.
"""

from typing import Any, Dict, Optional, Sequence, Set

import numpy as np

from .base_agent import LegacyBanditAgent


class SCLUBAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 50,
        alpha: float = 0.5,
        alpha_cluster: float = 1.75,
        alpha_prob: float = 1.75,
        reg: float = 1.0,
        phase_cardinality: int = 2,
        incremental_linear_algebra: bool = False,
        sqrt_width: bool = True,
        **kwargs: Any,
    ):
        super().__init__(
            n_arms,
            dim,
            n_users=n_users,
            alpha=alpha,
            alpha_cluster=alpha_cluster,
            alpha_prob=alpha_prob,
            reg=reg,
            phase_cardinality=phase_cardinality,
            incremental_linear_algebra=incremental_linear_algebra,
            sqrt_width=sqrt_width,
            **kwargs,
        )
        self._n_users = n_users
        self._alpha = alpha
        self._alpha_cluster = alpha_cluster
        self._alpha_prob = alpha_prob
        self._reg = reg
        self._phase_card = phase_cardinality
        self._incremental_linear_algebra = bool(incremental_linear_algebra)
        self._sqrt_width = bool(sqrt_width)
        # Prior offsets: posterior precision is computed as
        #   M = (reg*I + V_prior) + V_accumulated,  b_eff = b_prior + b_accumulated.
        # When no prior is loaded these reduce to (reg*I) and 0 respectively,
        # preserving original SCLUB behavior.
        self._V_prior: np.ndarray = np.zeros((dim, dim))
        self._b_prior: np.ndarray = np.zeros(dim)

        self._user_V: np.ndarray = np.zeros((n_users, dim, dim))
        self._user_b: np.ndarray = np.zeros((n_users, dim))
        self._user_theta: np.ndarray = np.zeros((n_users, dim))
        self._user_Sinv: np.ndarray = np.zeros((n_users, dim, dim))
        self._user_t: np.ndarray = np.zeros(n_users, dtype=np.int64)

        self._clusters: Dict[int, Set[int]] = {}
        self._cluster_V: Dict[int, np.ndarray] = {}
        self._cluster_b: Dict[int, np.ndarray] = {}
        self._cluster_t: Dict[int, int] = {}
        self._cluster_Sinv: Dict[int, np.ndarray] = {}
        self._cluster_theta_estimate: Dict[int, np.ndarray] = {}
        self._cluster_theta_phase: Dict[int, np.ndarray] = {}
        self._cluster_T_phase: Dict[int, int] = {}
        self._cluster_checks: Dict[int, Dict[int, bool]] = {}
        self._cluster_checked_count: Dict[int, int] = {}
        self._cluster_fully_checked: Set[int] = set()

        self._user_cluster: np.ndarray = np.zeros(n_users, dtype=np.int64)
        self._next_cid: int = 0

        self._global_t: int = 0
        self._phase: int = 1
        self._steps_in_phase: int = 0
        self._phase_length: int = self._phase_card

        self._init_state()

    def _init_state(self) -> None:
        d = self.dim
        base_precision = np.eye(d) * self._reg + self._V_prior
        base_inverse = np.linalg.inv(base_precision)
        self._user_V[:] = 0.0
        self._user_b[:] = 0.0
        self._user_theta[:] = 0.0
        self._user_Sinv[:] = base_inverse
        self._user_t[:] = 0
        all_users = set(range(self._n_users))
        cid = 0
        self._clusters = {cid: all_users}
        self._cluster_V = {cid: np.zeros((d, d))}
        self._cluster_b = {cid: np.zeros(d)}
        self._cluster_t = {cid: 0}
        self._cluster_Sinv = {cid: base_inverse.copy()}
        self._cluster_theta_estimate = {cid: np.zeros(d)}
        self._cluster_theta_phase = {cid: np.zeros(d)}
        self._cluster_T_phase = {cid: 0}
        self._cluster_checks = {cid: {u: False for u in all_users}}
        self._cluster_checked_count = {cid: 0}
        self._cluster_fully_checked = set()
        self._user_cluster[:] = cid
        self._next_cid = 1
        self._global_t = 0
        self._phase = 1
        self._steps_in_phase = 0
        self._phase_length = self._phase_card

    def _init_phase(self) -> None:
        self._cluster_fully_checked.clear()
        for cid, users in self._clusters.items():
            self._cluster_checks[cid] = {u: False for u in users}
            self._cluster_checked_count[cid] = 0
            self._cluster_T_phase[cid] = self._cluster_t[cid]
            M = np.eye(self.dim) * self._reg + self._V_prior + self._cluster_V[cid]
            self._cluster_theta_phase[cid] = np.linalg.solve(
                M, self._b_prior + self._cluster_b[cid]
            )

    def _recommend(self, cid: int, items: np.ndarray) -> int:
        if self._incremental_linear_algebra:
            Minv = self._cluster_Sinv[cid]
            theta = self._cluster_theta_estimate[cid]
        else:
            M = np.eye(self.dim) * self._reg + self._V_prior + self._cluster_V[cid]
            Minv = np.linalg.inv(M)
            theta = Minv @ (self._b_prior + self._cluster_b[cid])
        means = items @ theta
        # Match the released SCLUB code, which uses the quadratic width directly.
        widths = np.maximum(np.sum((items @ Minv) * items, axis=1), 0.0)
        bonuses = np.sqrt(widths) if self._sqrt_width else widths
        scores = means + self._alpha * bonuses
        return int(np.argmax(scores))

    @staticmethod
    def _normalized_theta(theta: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(theta))
        if norm <= 1e-12:
            return theta.copy()
        return theta / norm

    def _cluster_theta(self, cid: int) -> np.ndarray:
        return self._cluster_theta_estimate[cid]

    def _recompute_cluster_theta(self, cid: int) -> None:
        M = np.eye(self.dim) * self._reg + self._V_prior + self._cluster_V[cid]
        self._cluster_theta_estimate[cid] = np.linalg.solve(
            M, self._b_prior + self._cluster_b[cid]
        )
        if self._incremental_linear_algebra:
            self._cluster_Sinv[cid] = np.linalg.inv(M)

    @staticmethod
    def _rank_one_update(
        Sinv: np.ndarray,
        theta: np.ndarray,
        x: np.ndarray,
        reward: float,
    ) -> None:
        """Apply ``S += xx^T`` and ``b += reward*x`` in-place.

        The fast path keeps the accumulated matrices as the source of truth for
        Split/Merge, while using this inverse/theta update for ordinary online
        observations.  Structural changes call ``_recompute_cluster_theta`` and
        therefore refresh the inverse from the aggregate matrix.
        """

        v = Sinv @ x
        denom = 1.0 + float(x @ v)
        if denom <= 0.0 or not np.isfinite(denom):
            raise FloatingPointError("invalid Sherman-Morrison denominator")
        theta += v * (float(reward) - float(x @ theta)) / denom
        Sinv -= np.outer(v, v) / denom

    def _should_split(self, user_id: int, cid: int) -> bool:
        t_u = int(self._user_t[user_id])
        t_c = self._cluster_t[cid]
        if t_u == 0 or t_c == 0:
            return False
        theta_u = self._normalized_theta(self._user_theta[user_id])
        theta_c = self._normalized_theta(self._cluster_theta(cid))
        cb_u = np.sqrt((1 + np.log(1 + t_u)) / (1 + t_u))
        cb_c = np.sqrt((1 + np.log(1 + t_c)) / (1 + t_c))
        if np.linalg.norm(theta_u - theta_c) > self._alpha_cluster * (cb_u + cb_c):
            return True
        t = max(self._global_t, 1)
        p_u = t_u / t
        fact_t = np.sqrt((1 + np.log(1 + t)) / (1 + t))
        cluster_users = self._clusters[cid]
        if len(cluster_users) > 1:
            other_ids = np.fromiter(
                (other_id for other_id in cluster_users if other_id != user_id),
                dtype=np.int64,
            )
            other_probabilities = self._user_t[other_ids] / t
            if np.any(
                np.abs(p_u - other_probabilities) > self._alpha_prob * 2 * fact_t
            ):
                return True
        return False

    def _split(self, user_id: int) -> None:
        cid = int(self._user_cluster[user_id])
        checks = self._cluster_checks[cid]
        if cid not in self._cluster_checked_count:
            self._cluster_checked_count[cid] = sum(checks.values())
        if not checks.get(user_id, False):
            checks[user_id] = True
            self._cluster_checked_count[cid] += 1
            if self._cluster_checked_count[cid] == len(checks):
                self._cluster_fully_checked.add(cid)
        if not self._should_split(user_id, cid):
            return
        if len(self._clusters[cid]) <= 1:
            return
        self._clusters[cid].discard(user_id)
        self._cluster_V[cid] -= self._user_V[user_id]
        self._cluster_b[cid] -= self._user_b[user_id]
        self._cluster_t[cid] -= int(self._user_t[user_id])
        if checks.pop(user_id, False):
            self._cluster_checked_count[cid] -= 1
        if checks and self._cluster_checked_count[cid] == len(checks):
            self._cluster_fully_checked.add(cid)
        else:
            self._cluster_fully_checked.discard(cid)
        if len(self._clusters[cid]) == 0:
            del self._clusters[cid]
            del self._cluster_V[cid]
            del self._cluster_b[cid]
            del self._cluster_t[cid]
            if self._incremental_linear_algebra:
                del self._cluster_Sinv[cid]
            del self._cluster_theta_estimate[cid]
            del self._cluster_checks[cid]
            del self._cluster_checked_count[cid]
        else:
            self._recompute_cluster_theta(cid)
        new_cid = self._next_cid
        self._next_cid += 1
        self._clusters[new_cid] = {user_id}
        self._cluster_V[new_cid] = self._user_V[user_id].copy()
        self._cluster_b[new_cid] = self._user_b[user_id].copy()
        self._cluster_t[new_cid] = int(self._user_t[user_id])
        if self._incremental_linear_algebra:
            self._recompute_cluster_theta(new_cid)
        else:
            self._cluster_theta_estimate[new_cid] = self._user_theta[user_id].copy()
        self._cluster_theta_phase[new_cid] = self._cluster_theta_phase.get(
            cid, np.zeros(self.dim)
        ).copy()
        self._cluster_T_phase[new_cid] = self._cluster_T_phase.get(cid, 0)
        self._cluster_checks[new_cid] = {user_id: False}
        self._cluster_checked_count[new_cid] = 0
        self._cluster_fully_checked.discard(new_cid)
        self._user_cluster[user_id] = new_cid

    def _cluster_all_checked(self, cid: int) -> bool:
        checks = self._cluster_checks.get(cid, {})
        if not checks:
            return False
        checked_count = self._cluster_checked_count.get(cid)
        if checked_count is None:
            # Keep compatibility with diagnostics/tests that construct the
            # cluster dictionaries directly instead of using _init_state.
            return all(checks.values())
        if checked_count == 0 and all(checks.values()):
            # A manually reconstructed cluster may retain the initial counter
            # while replacing its check dictionary.  Normal online state never
            # reaches this branch because a true check increments the counter.
            return True
        return checked_count == len(checks)

    def _should_merge(self, c1: int, c2: int) -> bool:
        t1, t2 = self._cluster_t[c1], self._cluster_t[c2]
        if t1 == 0 or t2 == 0:
            return False
        theta1 = self._normalized_theta(self._cluster_theta(c1))
        theta2 = self._normalized_theta(self._cluster_theta(c2))
        cb1 = np.sqrt((1 + np.log(1 + t1)) / (1 + t1))
        cb2 = np.sqrt((1 + np.log(1 + t2)) / (1 + t2))
        if np.linalg.norm(theta1 - theta2) >= self._alpha_cluster * (cb1 + cb2):
            return False
        t = max(self._global_t, 1)
        n_users_c1 = len(self._clusters[c1])
        n_users_c2 = len(self._clusters[c2])
        p1 = (t1 / (n_users_c1 * t)) if n_users_c1 > 0 else 0
        p2 = (t2 / (n_users_c2 * t)) if n_users_c2 > 0 else 0
        fact_t = np.sqrt((1 + np.log(1 + t)) / (1 + t))
        if abs(p1 - p2) >= self._alpha_prob * 0.5 * fact_t:
            return False
        return True

    def _merge(self) -> None:
        # The supplementary algorithm checks Merge every round.  Vectorize the
        # pair table, then refresh the surviving row after each ordered merge.
        if self._cluster_fully_checked:
            cids = sorted(
                cid
                for cid in self._cluster_fully_checked
                if cid in self._clusters and self._cluster_t[cid] > 0
            )
        else:
            cids = [
                cid
                for cid in sorted(self._clusters)
                if self._cluster_all_checked(cid) and self._cluster_t[cid] > 0
            ]
        if len(cids) < 2:
            return

        theta = np.vstack(
            [self._normalized_theta(self._cluster_theta(cid)) for cid in cids]
        )
        counts = np.asarray([self._cluster_t[cid] for cid in cids], dtype=float)
        sizes = np.asarray([len(self._clusters[cid]) for cid in cids], dtype=float)
        confidence = np.sqrt((1.0 + np.log1p(counts)) / (1.0 + counts))
        global_t = max(self._global_t, 1)
        frequencies = counts / (sizes * global_t)
        fact_t = np.sqrt((1.0 + np.log1p(global_t)) / (1.0 + global_t))
        distances = np.linalg.norm(theta[:, None, :] - theta[None, :, :], axis=2)
        eligible = (
            distances
            < self._alpha_cluster * (confidence[:, None] + confidence[None, :])
        ) & (
            np.abs(frequencies[:, None] - frequencies[None, :])
            < self._alpha_prob * 0.5 * fact_t
        )
        np.fill_diagonal(eligible, False)
        active = np.ones(len(cids), dtype=bool)

        for i, c1 in enumerate(cids):
            if not active[i]:
                continue
            for j in range(i + 1, len(cids)):
                if not active[j] or not eligible[i, j]:
                    continue
                c2 = cids[j]
                for uid in self._clusters[c2]:
                    self._user_cluster[uid] = c1
                self._clusters[c1] |= self._clusters[c2]
                self._cluster_V[c1] += self._cluster_V[c2]
                self._cluster_b[c1] += self._cluster_b[c2]
                self._cluster_t[c1] += self._cluster_t[c2]
                self._recompute_cluster_theta(c1)
                checked_c1 = self._cluster_checked_count.get(
                    c1, sum(self._cluster_checks[c1].values())
                )
                checked_c2 = self._cluster_checked_count.get(
                    c2, sum(self._cluster_checks[c2].values())
                )
                self._cluster_checks[c1].update(self._cluster_checks[c2])
                self._cluster_checked_count[c1] = checked_c1 + checked_c2
                if self._cluster_checked_count[c1] == len(self._cluster_checks[c1]):
                    self._cluster_fully_checked.add(c1)
                else:
                    self._cluster_fully_checked.discard(c1)
                self._cluster_fully_checked.discard(c2)
                del self._clusters[c2]
                del self._cluster_V[c2]
                del self._cluster_b[c2]
                del self._cluster_t[c2]
                if self._incremental_linear_algebra:
                    del self._cluster_Sinv[c2]
                del self._cluster_theta_estimate[c2]
                del self._cluster_checks[c2]
                self._cluster_checked_count.pop(c2, None)
                active[j] = False

                counts[i] = self._cluster_t[c1]
                sizes[i] = len(self._clusters[c1])
                theta[i] = self._normalized_theta(self._cluster_theta(c1))
                confidence[i] = np.sqrt(
                    (1.0 + np.log1p(counts[i])) / (1.0 + counts[i])
                )
                frequencies[i] = counts[i] / (sizes[i] * global_t)
                row_distances = np.linalg.norm(theta - theta[i], axis=1)
                row_eligible = (
                    row_distances
                    < self._alpha_cluster * (confidence + confidence[i])
                ) & (
                    np.abs(frequencies - frequencies[i])
                    < self._alpha_prob * 0.5 * fact_t
                )
                row_eligible &= active
                row_eligible[i] = False
                eligible[i, :] = row_eligible
                eligible[:, i] = row_eligible

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        user_id = kwargs.get("user_id", 0)
        cid = int(self._user_cluster[user_id])
        actions, items = self._resolve_action_context(context, available_actions)
        return int(actions[self._recommend(cid, items)])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        user_id = info.get("user_id", 0)
        x = context[action].astype(np.float64)
        d = self.dim
        self._global_t += 1
        self._steps_in_phase += 1
        if self._steps_in_phase > self._phase_length:
            self._phase += 1
            self._phase_length = self._phase_card**self._phase
            self._steps_in_phase = 1
            self._init_phase()
        self._user_V[user_id] += np.outer(x, x)
        self._user_b[user_id] += reward * x
        self._user_t[user_id] += 1
        if self._incremental_linear_algebra:
            self._rank_one_update(
                self._user_Sinv[user_id],
                self._user_theta[user_id],
                x,
                reward,
            )
        else:
            M_u = np.eye(d) * self._reg + self._V_prior + self._user_V[user_id]
            self._user_theta[user_id] = np.linalg.solve(
                M_u, self._b_prior + self._user_b[user_id]
            )
        cid = int(self._user_cluster[user_id])
        if cid in self._cluster_V:
            self._cluster_V[cid] += np.outer(x, x)
            self._cluster_b[cid] += reward * x
            self._cluster_t[cid] += 1
            if self._incremental_linear_algebra:
                self._rank_one_update(
                    self._cluster_Sinv[cid],
                    self._cluster_theta_estimate[cid],
                    x,
                    reward,
                )
            else:
                self._recompute_cluster_theta(cid)
        self._split(user_id)
        self._merge()

    def reset(self) -> None:
        self._init_state()

    def load_prior(self, A_init: np.ndarray, b_init: np.ndarray) -> None:
        """Seed every user/cluster posterior with the same (A, b) prior.

        Implemented as an external offset on the precision matrix and on b,
        so the existing ``cluster_V = sum(user_V)`` invariants are preserved
        across split/merge operations — only online accumulation enters
        ``_user_V`` and ``_cluster_V``.
        """
        d = self.dim
        if A_init.shape != (d, d):
            raise ValueError(f"A_init shape {A_init.shape} != ({d},{d})")
        if b_init.shape != (d,):
            raise ValueError(f"b_init shape {b_init.shape} != ({d},)")
        self._V_prior = A_init.astype(np.float64) - self._reg * np.eye(d)
        self._b_prior = b_init.astype(np.float64).copy()
        base_inverse = np.linalg.inv(A_init.astype(np.float64))
        self._user_Sinv[:] = base_inverse
        for user_id in range(self._n_users):
            M_u = np.eye(d) * self._reg + self._V_prior + self._user_V[user_id]
            self._user_theta[user_id] = np.linalg.solve(
                M_u, self._b_prior + self._user_b[user_id]
            )
        for cid in self._clusters:
            self._recompute_cluster_theta(cid)

    @property
    def n_clusters_current(self) -> int:
        return len(self._clusters)

    @property
    def cluster_assignments(self) -> np.ndarray:
        return self._user_cluster.copy()
