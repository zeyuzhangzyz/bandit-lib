"""
COFIBA agent — COllaborative FIltering BAndits — self-contained.

Simultaneously clusters users and items.

Reference:
    Li, Karatzoglou & Gentile, "Collaborative Filtering Bandits", SIGIR 2016.
"""

from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore

from .base_agent import LegacyBanditAgent


class COFIBAAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 50,
        total_items: int = 200,
        alpha: float = 0.5,
        alpha_cluster: float = 1.75,
        reg: float = 1.0,
        item_pool: Any = None,
        check_interval: int = 1,
        **kwargs: Any,
    ):
        if nx is None:
            raise ImportError("COFIBAAgent requires networkx.  pip install networkx")
        super().__init__(
            n_arms,
            dim,
            n_users=n_users,
            total_items=total_items,
            alpha=alpha,
            alpha_cluster=alpha_cluster,
            reg=reg,
            check_interval=check_interval,
            **kwargs,
        )
        self._n_users = n_users
        self._total_items = total_items
        self._alpha = alpha
        self._alpha_cluster = alpha_cluster
        self._reg = reg
        self._check_interval = max(1, check_interval)
        self._step_counter = 0
        self._item_pool = item_pool

        self._user_V: np.ndarray = np.zeros((n_users, dim, dim))
        self._user_b: np.ndarray = np.zeros((n_users, dim))
        self._user_theta: np.ndarray = np.zeros((n_users, dim))
        self._user_t: np.ndarray = np.zeros(n_users, dtype=np.int64)

        self._item_features: Dict[int, np.ndarray] = {}
        self._GI: Any = None
        self._item_ind: np.ndarray = np.zeros(total_items, dtype=np.int64)
        self._item_clusters: Dict[int, Set[int]] = {}
        self._next_item_cid: int = 0
        self._G: Dict[int, Any] = {}
        self._init_state()

    def _init_state(self) -> None:
        n = self._n_users
        L = self._total_items
        self._user_V[:] = 0.0
        self._user_b[:] = 0.0
        self._user_theta[:] = 0.0
        self._user_t[:] = 0
        self._item_features = {}
        if self._item_pool is not None:
            for i in range(min(len(self._item_pool), L)):
                self._item_features[i] = self._item_pool[i].copy()
        self._GI = nx.complete_graph(L)
        self._item_clusters = {0: set(range(L))}
        self._item_ind = np.zeros(L, dtype=np.int64)
        self._next_item_cid = 1
        self._G = {0: nx.complete_graph(n)}
        self._step_counter = 0

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        user_id: int = kwargs.get("user_id", 0)
        item_indices = kwargs.get("item_indices", None)
        actions, items = self._resolve_action_context(context, available_actions)
        if item_indices is None:
            item_indices_list: List[int] = [int(action) for action in actions]
        else:
            all_item_indices = list(item_indices)
            if len(all_item_indices) != len(context):
                raise ValueError("item_indices must align with context rows")
            item_indices_list = [all_item_indices[int(action)] for action in actions]
        n_presented = len(items)
        scores = np.full(n_presented, -np.inf)
        cluster_items: Dict[int, List[int]] = {}
        for local_idx in range(n_presented):
            global_idx = item_indices_list[local_idx]
            ic = int(self._item_ind[global_idx])
            if ic not in cluster_items:
                cluster_items[ic] = []
            cluster_items[ic].append(local_idx)
        for ic, local_indices in cluster_items.items():
            if ic not in self._G:
                for li in local_indices:
                    scores[li] = 0.0
                continue
            G_ic = self._G[ic]
            if not G_ic.has_node(user_id):
                for li in local_indices:
                    scores[li] = 0.0
                continue
            user_cc = nx.node_connected_component(G_ic, user_id)
            V_agg = np.zeros((self.dim, self.dim))
            b_agg = np.zeros(self.dim)
            for u in user_cc:
                V_agg += self._user_V[u]
                b_agg += self._user_b[u]
            M = np.eye(self.dim) * self._reg + V_agg
            try:
                Minv = np.linalg.inv(M)
                theta = Minv @ b_agg
            except np.linalg.LinAlgError:
                for li in local_indices:
                    scores[li] = float(self._rng.uniform(0, 1))
                continue
            X = items[local_indices].astype(np.float64)
            means = X @ theta
            bonuses = np.sqrt(np.maximum(np.sum((X @ Minv) * X, axis=1), 0.0))
            ucb = means + self._alpha * bonuses
            for i, li in enumerate(local_indices):
                scores[li] = ucb[i]
        return int(actions[int(np.argmax(scores))])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        user_id: int = info.get("user_id", 0)
        item_indices = info.get("item_indices", None)
        x = context[action].astype(np.float64)
        self._user_V[user_id] += np.outer(x, x)
        self._user_b[user_id] += reward * x
        self._user_t[user_id] += 1
        M_u = np.eye(self.dim) * self._reg + self._user_V[user_id]
        self._user_theta[user_id] = np.linalg.solve(M_u, self._user_b[user_id])
        if item_indices is not None:
            for li in range(len(context)):
                gidx = int(item_indices[li])
                if gidx not in self._item_features:
                    self._item_features[gidx] = context[li].copy()
        if item_indices is not None:
            selected_global = int(item_indices[action])
        else:
            selected_global = action
        self._step_counter += 1
        ic = int(self._item_ind[selected_global])
        self._update_user_graph(user_id, ic, x)
        if self._step_counter % self._check_interval == 0:
            self._update_item_graph(user_id, selected_global)

    def _update_user_graph(self, user_id: int, ic: int, x: np.ndarray) -> None:
        if ic not in self._G:
            return
        G = self._G[ic]
        if not G.has_node(user_id):
            return
        theta_u = self._user_theta[user_id]
        t_u = int(self._user_t[user_id])
        if t_u == 0:
            return
        cb_u = np.sqrt((1 + np.log(1 + t_u)) / (1 + t_u))
        to_remove = []
        for nb in G.neighbors(user_id):
            t_nb = int(self._user_t[nb])
            if t_nb == 0:
                continue
            theta_nb = self._user_theta[nb]
            diff = float(np.abs(np.dot(theta_u - theta_nb, x)))
            cb_nb = np.sqrt((1 + np.log(1 + t_nb)) / (1 + t_nb))
            if diff > self._alpha_cluster * (cb_u + cb_nb):
                to_remove.append((user_id, nb))
        for e in to_remove:
            G.remove_edge(*e)

    def _update_item_graph(self, user_id: int, selected_global: int) -> None:
        kk = selected_global
        t_u = int(self._user_t[user_id])
        if t_u == 0:
            return
        if kk not in self._item_features:
            return
        C0 = set(nx.node_connected_component(self._GI, kk))
        neighbors = [l for l in self._GI.neighbors(kk) if l != kk]
        if not neighbors:
            return
        theta_u = self._user_theta[user_id]
        diffs = theta_u[np.newaxis, :] - self._user_theta
        cb_u = np.sqrt((1 + np.log(1 + t_u)) / (1 + t_u))
        safe_ts = np.maximum(self._user_t.astype(float), 1e-10)
        cbs = np.sqrt((1 + np.log(1 + safe_ts)) / (1 + safe_ts))
        thresholds = self._alpha_cluster * (cb_u + cbs)
        active = self._user_t > 0
        active[user_id] = False
        x_kk = self._item_features[kk]
        proj_kk = np.abs(diffs @ x_kk)
        agree_kk = (~active) | (proj_kk < thresholds)
        agree_kk[user_id] = False
        N0 = frozenset(np.where(agree_kk)[0])
        edges_to_remove: List = []
        for l in neighbors:
            if l in self._item_features:
                x_l = self._item_features[l]
                proj_l = np.abs(diffs @ x_l)
                agree_l = (~active) | (proj_l < thresholds)
                agree_l[user_id] = False
                Nl = frozenset(np.where(agree_l)[0])
            else:
                Nl = N0
            if N0 != Nl:
                edges_to_remove.append((kk, l))
        for e in edges_to_remove:
            self._GI.remove_edge(*e)
        C = set(nx.node_connected_component(self._GI, kk))
        if C != C0:
            self._split_item_cluster(kk, C, C0)

    def _split_item_cluster(self, kk: int, C: Set[int], C0: Set[int]) -> None:
        ic = int(self._item_ind[kk])
        self._item_clusters[ic] = C
        for l in C:
            self._item_ind[l] = ic
        self._G[ic] = nx.complete_graph(self._n_users)
        remaining = C0 - C
        while remaining:
            pick = next(iter(remaining))
            new_cc = set(nx.node_connected_component(self._GI, pick))
            new_ic = self._next_item_cid
            self._next_item_cid += 1
            self._item_clusters[new_ic] = new_cc
            for l in new_cc:
                self._item_ind[l] = new_ic
            self._G[new_ic] = nx.complete_graph(self._n_users)
            remaining -= new_cc

    def reset(self) -> None:
        self._reset_rng()
        self._init_state()

    @property
    def n_clusters_current(self) -> int:
        return sum(nx.number_connected_components(self._G[ic]) for ic in self._G)

    @property
    def n_item_clusters_current(self) -> int:
        return len(self._item_clusters)

    @property
    def cluster_assignments(self) -> np.ndarray:
        if 0 not in self._G:
            if not self._G:
                return np.zeros(self._n_users, dtype=np.int64)
            ic = next(iter(self._G))
        else:
            ic = 0
        G = self._G[ic]
        assignments = np.zeros(self._n_users, dtype=np.int64)
        cid = 0
        seen = set()
        for u in range(self._n_users):
            if u in seen:
                continue
            cc = set(nx.node_connected_component(G, u))
            for v in cc:
                assignments[v] = cid
                seen.add(v)
            cid += 1
        return assignments
