"""
LOCB agent — Local Overlapping Clustering of Bandits — self-contained.

Seed-based overlapping clusters. Users can belong to multiple clusters.

Reference:
    "LOCB: Local Online Clustering of Bandits" (2020).
"""

from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from .base_agent import LegacyBanditAgent


class LOCBAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 50,
        num_seeds: int = 20,
        alpha: float = 0.5,
        gamma: float = 0.2,
        delta: float = 0.1,
        reg: float = 1.0,
        detect_cluster: bool = False,
        sqrt_width: bool = True,
        released_code: bool = False,
        **kwargs: Any,
    ):
        """Defaults follow the released LOCB code (gamma 0.2, 20 seeds).

        ``sqrt_width=False`` uses that code's width beta*x'S^-1x. ``released_code``
        also reproduces three behaviours of that code: cluster inverses are not
        refreshed after a membership change, every user acts on its own model
        from round 40,000 on, and the first round picks arm 0 (its beta is nan
        there). ``alpha`` is not used: the width scale is beta(N, t).
        """
        super().__init__(
            n_arms,
            dim,
            n_users=n_users,
            num_seeds=num_seeds,
            alpha=alpha,
            gamma=gamma,
            delta=delta,
            reg=reg,
            detect_cluster=detect_cluster,
            **kwargs,
        )
        self._n_users = n_users
        self._num_seeds = min(num_seeds, n_users)
        self._alpha = alpha
        self._gamma = gamma
        self._delta = delta
        self._reg = reg
        self._detect_cluster = detect_cluster
        self._sqrt_width = bool(sqrt_width)
        self._released_code = bool(released_code)

        self._user_V: np.ndarray = np.zeros((n_users, dim, dim))
        self._user_b: np.ndarray = np.zeros((n_users, dim))
        self._user_Vinv: np.ndarray = np.zeros((n_users, dim, dim))
        self._user_theta: np.ndarray = np.zeros((n_users, dim))
        self._user_N: np.ndarray = np.zeros(n_users, dtype=np.int64)

        self._seeds: np.ndarray = np.array([], dtype=np.int64)
        self._cluster_users: Dict[int, Set[int]] = {}
        self._cluster_V: Dict[int, np.ndarray] = {}
        self._cluster_b: Dict[int, np.ndarray] = {}
        self._cluster_Vinv: Dict[int, np.ndarray] = {}
        self._cluster_theta: Dict[int, np.ndarray] = {}
        self._cluster_N: Dict[int, int] = {}
        self._seed_finished: Dict[int, bool] = {}
        self._user_clusters: Dict[int, List[int]] = {}

        self._global_t: int = 0
        self._init_state()

    def _init_state(self) -> None:
        d = self.dim
        self._user_V[:] = 0.0
        self._user_b[:] = 0.0
        self._user_theta[:] = 0.0
        self._user_N[:] = 0
        for i in range(self._n_users):
            self._user_Vinv[i] = np.eye(d) / self._reg
        self._seeds = self._rng.choice(self._n_users, self._num_seeds, replace=False).astype(
            np.int64
        )
        all_users = set(range(self._n_users))
        self._cluster_users = {}
        self._cluster_V = {}
        self._cluster_b = {}
        self._cluster_Vinv = {}
        self._cluster_theta = {}
        self._cluster_N = {}
        self._seed_finished = {}
        for seed in self._seeds:
            self._cluster_users[seed] = set(all_users)
            self._cluster_V[seed] = np.eye(d) * self._reg
            self._cluster_b[seed] = np.zeros(d)
            self._cluster_Vinv[seed] = np.eye(d) / self._reg
            self._cluster_theta[seed] = np.zeros(d)
            self._cluster_N[seed] = 1  # as in the released code; N enters beta
            self._seed_finished[seed] = False
        self._user_clusters = {i: list(self._seeds) for i in range(self._n_users)}
        self._global_t = 0

    def _beta(self, N: int, t: int) -> float:
        t = max(t, 1)
        return float(np.sqrt(self.dim * np.log(1 + N / self.dim) + 4 * np.log(t) + np.log(2)) + 1)

    def _factT(self, N: int) -> float:
        if self._detect_cluster:
            delta_adj = self._delta / self._n_users
            t = max(self._global_t, 1)
            nu = np.sqrt(2 * self.dim * np.log(1 + t) + 2 * np.log(2 / delta_adj)) + 1
            de = np.sqrt(1 + N / 4) * (self._n_users ** (1.0 / 3))
            return float(nu / de)
        else:
            N = max(int(N), 0)
            return float(np.sqrt((1 + np.log(1 + N)) / (1 + N)))

    def _select_item_ucb(
        self, Vinv: np.ndarray, theta: np.ndarray, items: np.ndarray, N: int, t: int
    ) -> tuple:
        means = items @ theta
        beta = self._beta(N, t)
        widths = np.sum((items @ Vinv) * items, axis=1)
        bonuses = beta * (np.sqrt(widths) if self._sqrt_width else widths)
        ucbs = means + bonuses
        best_idx = int(np.argmax(ucbs))
        return float(ucbs[best_idx]), best_idx

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        user_id = kwargs.get("user_id", 0)
        actions, items = self._resolve_action_context(context, available_actions)
        if self._released_code and self._global_t == 0:
            return int(actions[0])
        clusters = self._user_clusters.get(user_id, [])
        use_clusters = not (self._released_code and self._global_t >= 40000)
        if len(clusters) > 0 and use_clusters:
            best_ucb = -np.inf
            best_item = 0
            for seed in clusters:
                ucb_val, item_idx = self._select_item_ucb(
                    self._cluster_Vinv[seed],
                    self._cluster_theta[seed],
                    items,
                    self._cluster_N[seed],
                    max(self._global_t, 1),
                )
                if ucb_val > best_ucb:
                    best_ucb = ucb_val
                    best_item = item_idx
            return int(actions[best_item])
        else:
            _, best_item = self._select_item_ucb(
                self._user_Vinv[user_id],
                self._user_theta[user_id],
                items,
                int(self._user_N[user_id]),
                max(self._global_t, 1),
            )
            return int(actions[best_item])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        user_id = info.get("user_id", 0)
        items = context
        x = items[action].astype(np.float64)
        d = self.dim
        self._global_t += 1
        self._user_V[user_id] += np.outer(x, x)
        self._user_b[user_id] += reward * x
        self._user_N[user_id] += 1
        M_user = np.eye(d) * self._reg + self._user_V[user_id]
        self._user_Vinv[user_id] = np.linalg.inv(M_user)
        self._user_theta[user_id] = self._user_Vinv[user_id] @ self._user_b[user_id]
        for seed in list(self._user_clusters.get(user_id, [])):
            self._cluster_V[seed] += np.outer(x, x)
            self._cluster_b[seed] += reward * x
            self._cluster_N[seed] += 1
            self._cluster_Vinv[seed] = np.linalg.inv(self._cluster_V[seed])
            self._cluster_theta[seed] = self._cluster_Vinv[seed] @ self._cluster_b[seed]
        self._update_clusters(user_id)

    def _update_clusters(self, user_id: int) -> None:
        for seed in self._seeds:
            if self._seed_finished.get(seed, False):
                continue
            in_cluster = user_id in self._cluster_users[seed]
            diff = self._user_theta[user_id] - self._user_theta[seed]
            dist = float(np.linalg.norm(diff))
            threshold = self._factT(int(self._user_N[user_id])) + self._factT(
                int(self._user_N[seed])
            )
            if in_cluster and dist > threshold:
                self._cluster_users[seed].discard(user_id)
                if seed in self._user_clusters.get(user_id, []):
                    self._user_clusters[user_id].remove(seed)
                self._cluster_V[seed] = self._cluster_V[seed] - self._user_V[user_id]
                self._cluster_b[seed] = self._cluster_b[seed] - self._user_b[user_id]
                self._cluster_N[seed] = max(0, self._cluster_N[seed] - int(self._user_N[user_id]))
            elif not in_cluster and dist < threshold:
                self._cluster_users[seed].add(user_id)
                if user_id not in self._user_clusters:
                    self._user_clusters[user_id] = []
                self._user_clusters[user_id].append(seed)
                self._cluster_V[seed] = self._cluster_V[seed] + self._user_V[user_id]
                self._cluster_b[seed] = self._cluster_b[seed] + self._user_b[user_id]
                self._cluster_N[seed] += int(self._user_N[user_id])
            thre = self._gamma if self._detect_cluster else self._gamma / 4
            if self._factT(int(self._user_N[seed])) <= thre:
                self._seed_finished[seed] = True
        if self._released_code:
            return
        for seed in self._seeds:
            if not self._seed_finished.get(seed, False):
                try:
                    self._cluster_Vinv[seed] = np.linalg.inv(self._cluster_V[seed])
                    self._cluster_theta[seed] = self._cluster_Vinv[seed] @ self._cluster_b[seed]
                except np.linalg.LinAlgError:
                    pass

    def reset(self) -> None:
        self._reset_rng()
        self._init_state()

    @property
    def n_clusters_current(self) -> int:
        return sum(1 for s in self._seeds if not self._seed_finished.get(s, False))

    @property
    def cluster_assignments(self) -> Dict[int, List[int]]:
        return {uid: list(seeds) for uid, seeds in self._user_clusters.items()}

    @property
    def seeds(self) -> np.ndarray:
        return self._seeds.copy()
