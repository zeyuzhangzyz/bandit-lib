"""
CLUB agent — CLUstering of Bandits — self-contained implementation.

Maintains a graph over users; edges are deleted when estimated
preference vectors diverge. Clusters are the connected components.

Reference:
    Gentile et al., "Online Clustering of Bandits", ICML 2014.
"""

from typing import Any, Dict, Optional, Sequence, Set

import numpy as np

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore

from .base_agent import LegacyBanditAgent


class CLUBAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 50,
        alpha: float = 0.5,
        alpha_cluster: float = 1.75,
        reg: float = 1.0,
        check_interval: int = 1,
        sqrt_width: bool = True,
        normalize_theta: bool = False,
        **kwargs: Any,
    ):
        """``sqrt_width`` and ``normalize_theta`` select the variant.

        Gentile et al. (2014) use the square-root width and compare raw
        estimates (the defaults). The CLUB copy released with UniCLUB uses the
        quadratic width alpha*x'M^-1x and compares unit-normalised estimates.
        """
        if nx is None:
            raise ImportError("CLUBAgent requires networkx.  pip install networkx")
        super().__init__(
            n_arms,
            dim,
            n_users=n_users,
            alpha=alpha,
            alpha_cluster=alpha_cluster,
            reg=reg,
            check_interval=check_interval,
            **kwargs,
        )
        self._n_users = n_users
        self._alpha = alpha
        self._alpha_cluster = alpha_cluster
        self._reg = reg
        self._check_interval = check_interval
        self._sqrt_width = bool(sqrt_width)
        self._normalize_theta = bool(normalize_theta)
        self._step_counter = 0
        self._V_prior: np.ndarray = np.zeros((dim, dim))
        self._b_prior: np.ndarray = np.zeros(dim)

        self._user_V: np.ndarray = np.zeros((n_users, dim, dim))
        self._user_b: np.ndarray = np.zeros((n_users, dim))
        self._user_theta: np.ndarray = np.zeros((n_users, dim))
        self._user_t: np.ndarray = np.zeros(n_users, dtype=np.int64)

        self._clusters: Dict[int, Set[int]] = {}
        self._cluster_V: Dict[int, np.ndarray] = {}
        self._cluster_b: Dict[int, np.ndarray] = {}
        self._user_cluster: np.ndarray = np.zeros(n_users, dtype=np.int64)
        self._G: Any = None
        self._next_cluster_id: int = 0
        self._step_counter = 0
        self._init_state()

    def _init_state(self) -> None:
        d = self.dim
        self._user_V[:] = 0.0
        self._user_b[:] = 0.0
        self._user_theta[:] = 0.0
        self._user_t[:] = 0
        all_users = set(range(self._n_users))
        self._clusters = {0: all_users}
        self._cluster_V = {0: np.zeros((d, d))}
        self._cluster_b = {0: np.zeros(d)}
        self._user_cluster[:] = 0
        self._next_cluster_id = 1
        self._G = nx.complete_graph(self._n_users)

    def _cluster_theta(self, cid: int) -> np.ndarray:
        M = np.eye(self.dim) * self._reg + self._V_prior + self._cluster_V[cid]
        return np.linalg.solve(M, self._b_prior + self._cluster_b[cid])

    def _recommend(self, cid: int, items: np.ndarray) -> int:
        M = np.eye(self.dim) * self._reg + self._V_prior + self._cluster_V[cid]
        Minv = np.linalg.inv(M)
        theta = Minv @ (self._b_prior + self._cluster_b[cid])
        means = items @ theta
        widths = np.sum((items @ Minv) * items, axis=1)
        bonuses = np.sqrt(widths) if self._sqrt_width else widths
        scores = means + self._alpha * bonuses
        return int(np.argmax(scores))

    def _compared_theta(self, theta: np.ndarray) -> np.ndarray:
        """The estimate the edge test compares (unit-normalised if requested)."""
        if not self._normalize_theta:
            return theta
        norms = np.linalg.norm(theta, axis=-1, keepdims=True)
        return np.divide(theta, norms, out=np.array(theta, dtype=float), where=norms > 0)

    def _should_delete_edge(self, u1: int, u2: int) -> bool:
        t1, t2 = int(self._user_t[u1]), int(self._user_t[u2])
        if t1 == 0 or t2 == 0:
            return False
        theta1 = self._compared_theta(self._user_theta[u1])
        theta2 = self._compared_theta(self._user_theta[u2])
        cb1 = np.sqrt((1 + np.log(1 + t1)) / (1 + t1))
        cb2 = np.sqrt((1 + np.log(1 + t2)) / (1 + t2))
        return float(np.linalg.norm(theta1 - theta2)) > self._alpha_cluster * (cb1 + cb2)

    def _update_graph_and_clusters(self, user_id: int) -> None:
        neighbors = np.fromiter(self._G.neighbors(user_id), dtype=np.int64)
        if neighbors.size == 0:
            return
        user_t = int(self._user_t[user_id])
        neighbor_t = self._user_t[neighbors]
        eligible = neighbor_t > 0
        if user_t == 0 or not np.any(eligible):
            return
        confidence_user = np.sqrt((1.0 + np.log1p(user_t)) / (1.0 + user_t))
        confidence_neighbors = np.sqrt(
            (1.0 + np.log1p(neighbor_t[eligible])) / (1.0 + neighbor_t[eligible])
        )
        distances = np.linalg.norm(
            self._compared_theta(self._user_theta[neighbors[eligible]])
            - self._compared_theta(self._user_theta[user_id]),
            axis=1,
        )
        deleted = neighbors[eligible][
            distances > self._alpha_cluster * (confidence_user + confidence_neighbors)
        ]
        if deleted.size == 0:
            return
        self._G.remove_edges_from((user_id, int(neighbor)) for neighbor in deleted)
        old_cid = self._user_cluster[user_id]
        old_users = self._clusters[old_cid]
        cc = set(nx.node_connected_component(self._G, user_id))
        if len(cc) >= len(old_users):
            return
        self._clusters[old_cid] = cc
        self._cluster_V[old_cid] = sum(self._user_V[u] for u in cc)
        self._cluster_b[old_cid] = sum(self._user_b[u] for u in cc)
        remaining = old_users - cc
        while remaining:
            pick = next(iter(remaining))
            new_cc = set(nx.node_connected_component(self._G, pick))
            new_cid = self._next_cluster_id
            self._next_cluster_id += 1
            self._clusters[new_cid] = new_cc
            self._cluster_V[new_cid] = sum(self._user_V[u] for u in new_cc)
            self._cluster_b[new_cid] = sum(self._user_b[u] for u in new_cc)
            for u in new_cc:
                self._user_cluster[u] = new_cid
            remaining -= new_cc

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
        self._user_V[user_id] += np.outer(x, x)
        self._user_b[user_id] += reward * x
        self._user_t[user_id] += 1
        M_user = np.eye(d) * self._reg + self._V_prior + self._user_V[user_id]
        self._user_theta[user_id] = np.linalg.solve(
            M_user, self._b_prior + self._user_b[user_id]
        )
        cid = int(self._user_cluster[user_id])
        self._cluster_V[cid] += np.outer(x, x)
        self._cluster_b[cid] += reward * x
        self._step_counter += 1
        if self._step_counter % self._check_interval == 0:
            self._update_graph_and_clusters(user_id)

    def reset(self) -> None:
        self._init_state()

    def load_prior(self, A_init: np.ndarray, b_init: np.ndarray) -> None:
        """Seed every user/cluster posterior with the same (A, b) prior."""
        d = self.dim
        if A_init.shape != (d, d):
            raise ValueError(f"A_init shape {A_init.shape} != ({d},{d})")
        if b_init.shape != (d,):
            raise ValueError(f"b_init shape {b_init.shape} != ({d},)")
        self._V_prior = A_init.astype(np.float64) - self._reg * np.eye(d)
        self._b_prior = b_init.astype(np.float64).copy()
        theta0 = np.linalg.solve(np.eye(d) * self._reg + self._V_prior, self._b_prior)
        self._user_theta[:] = theta0

    @property
    def n_clusters_current(self) -> int:
        return len(self._clusters)

    @property
    def cluster_assignments(self) -> np.ndarray:
        return self._user_cluster.copy()
