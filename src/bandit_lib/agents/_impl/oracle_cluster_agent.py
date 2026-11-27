"""
Oracle clustering baseline (upper bound).

Pools per-user statistics by the *true* cluster assignment supplied via
:meth:`set_ground_truth`.  All users in the same ground-truth cluster share one
cluster-level LinUCB.  This is the best a clustering bandit could do if it
recovered the clusters perfectly, and serves as an upper bound that real
clustering algorithms (CLUB/SCLUB/LOCB/...) should approach but not exceed.

Pairs with the independent per-user baseline (``linucb_ind``) which is the
no-collaboration lower bound.
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent


class OracleClusterAgent(LegacyBanditAgent):
    """Cluster-pooled LinUCB using ground-truth cluster labels."""

    def __init__(self, n_arms: int, dim: int, alpha: float = 0.5,
                 reg: float = 1.0, **kwargs: Any):
        super().__init__(n_arms, dim, alpha=alpha, reg=reg, **kwargs)
        self.alpha = alpha
        self.reg = reg
        self._labels: Optional[np.ndarray] = None
        self._user_cluster: Dict[int, int] = {}
        self._cluster_V: Dict[int, np.ndarray] = {}
        self._cluster_b: Dict[int, np.ndarray] = {}

    def get_name(self) -> str:
        return "OracleCluster"

    def set_ground_truth(self, true_cluster_ids) -> None:
        """Inject the environment's true user->cluster assignment."""
        self._labels = np.asarray(true_cluster_ids, dtype=int).copy()
        self._user_cluster = {u: int(c) for u, c in enumerate(self._labels)}
        self.reset()

    def _ensure_cluster(self, cid: int) -> None:
        if cid not in self._cluster_V:
            self._cluster_V[cid] = np.zeros((self.dim, self.dim))
            self._cluster_b[cid] = np.zeros(self.dim)

    def _cluster_of(self, uid: int, info: Optional[Dict[str, Any]] = None) -> int:
        if uid in self._user_cluster:
            return self._user_cluster[uid]
        # Fall back to learning the mapping online from env feedback.
        if info is not None and "true_cluster" in info:
            cid = int(info["true_cluster"])
            self._user_cluster[uid] = cid
            return cid
        return -1

    def select_action(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> int:
        actions, candidates = self._resolve_action_context(context, available_actions)
        items = np.asarray(candidates, dtype=np.float64)
        uid = int(kwargs.get("user_id", 0))
        cid = self._cluster_of(uid)
        if cid < 0:
            V = np.zeros((self.dim, self.dim))
            b = np.zeros(self.dim)
        else:
            self._ensure_cluster(cid)
            V, b = self._cluster_V[cid], self._cluster_b[cid]
        M_inv = np.linalg.inv(np.eye(self.dim) * self.reg + V)
        theta = M_inv @ b
        means = items @ theta
        bonuses = np.sqrt(np.maximum(np.sum((items @ M_inv) * items, axis=1), 0.0))
        return int(actions[int(np.argmax(means + self.alpha * bonuses))])

    def update(self, context: np.ndarray, action: int, reward: float,
               **info: Any) -> None:
        uid = int(info.get("user_id", 0))
        cid = self._cluster_of(uid, info)
        if cid < 0:
            cid = 0
            self._user_cluster[uid] = 0
        self._ensure_cluster(cid)
        x = np.asarray(context, dtype=np.float64)[action]
        self._cluster_V[cid] += np.outer(x, x)
        self._cluster_b[cid] += reward * x

    def reset(self) -> None:
        self._cluster_V.clear()
        self._cluster_b.clear()
        if self._labels is not None:
            for cid in np.unique(self._labels):
                self._ensure_cluster(int(cid))

    @property
    def n_clusters_current(self) -> int:
        if self._labels is not None:
            return int(len(np.unique(self._labels)))
        return int(len(set(self._user_cluster.values())))

    @property
    def cluster_assignments(self) -> Optional[np.ndarray]:
        """Ground-truth assignment (oracle knows clusters perfectly)."""
        return self._labels.copy() if self._labels is not None else None
