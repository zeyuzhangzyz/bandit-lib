"""LC-CLUB for sequential feedback, adapted from the paper's NumPy reference.

See lcclub/baselines/readable/ac_uniclub.py, lcclub/certification.py and
lcclub/policies.py (phase_specs). The paper runner owns the accelerated kernels.
Copyright (c) 2026 Zeyu Zhang, Maoli Liu, Xiangxiang Dai, Zhuohua Li, Xuchuang Wang,
Xutong Liu, Mohammad Hajiesmaili, John C.S. Lui. MIT license (see LICENSE).
"""

import math
from numbers import Integral

import numpy as np

from ..linear_batch import single_ucb_action
from .linucb_ind_agent import LinUCBIndAgent


class LCCLUBAgent(LinUCBIndAgent):
    """Full-history sharing with direct neighbors and private LinUCB statistics."""

    def __init__(
        self,
        n_arms,
        dim,
        n_users,
        *,
        uniform,
        phase,
        coefficient,
        noise_bound,
        norm_bound,
        lambda_proxy,
        pairwise=False,
        gap=None,
        seed=None,
    ):
        if any(
            not isinstance(v, Integral) or isinstance(v, bool) or v < 1
            for v in (n_arms, dim, n_users)
        ):
            raise ValueError("n_arms, dim and n_users must be positive integers")
        if not uniform and n_arms < 2:
            raise ValueError("LC-CLUB-L requires n_arms >= 2")
        if phase and gap is not None:
            raise ValueError("Phase-LC-CLUB-L does not take a gap input")
        if not phase and (gap is None or not math.isfinite(gap) or gap <= 0):
            raise ValueError("Fixed LC-CLUB requires a finite positive gap lower bound")
        if any(not math.isfinite(v) or v <= 0 for v in (coefficient, norm_bound, lambda_proxy)):
            raise ValueError("coefficient, norm_bound and lambda_proxy must be finite and positive")
        if not math.isfinite(noise_bound) or noise_bound < 0:
            raise ValueError("noise_bound must be finite and nonnegative")
        super().__init__(n_arms, dim, n_users=n_users, seed=seed)
        self.uniform, self.phase, self.pairwise = uniform, phase, pairwise
        self.initial_gap = 2 * norm_bound if phase else gap
        self.coefficient, self.noise_bound = coefficient, noise_bound
        self.norm_bound, self.lambda_proxy = norm_bound, lambda_proxy
        self.reset()

    def _radius(self, count, uniform=False):
        n = count / (1.0 if uniform else math.log(self.n_arms))
        return self.coefficient * self.noise_bound * math.sqrt(
            self.dim / self.lambda_proxy * (1 + math.log1p(n)) / (1 + n)
        ) + self.norm_bound / (1 + n * self.lambda_proxy)

    def _quota(self, gap, uniform):
        # First strict crossing of Eq. (12), with ridge 1.

        lower, upper = 0, 1
        while self._radius(upper, uniform) >= gap / 4:
            lower, upper = upper, upper * 2
            if upper > 2**52:
                raise ValueError("Empirical crossing exceeds exactly representable counts")
        while lower + 1 < upper:
            mid = (lower + upper) // 2
            if self._radius(mid, uniform) < gap / 4:
                upper = mid
            else:
                lower = mid
        return upper

    def reset(self):
        super().reset()
        self._reset_rng()
        self.counts = np.zeros(self.n_users, dtype=np.int64)
        self._gram = {}
        self.neighbors = {}  # Membership means certified, including isolated users.
        if self.pairwise:
            self.provisional_neighbors = {}
            self._radii = np.full(self.n_users, self._radius(0))
        self.t = self.stage = 0
        self.gap = self.initial_gap
        self.quota = self._quota(self.gap, self.uniform)
        if self.phase:
            self._base = self.n_users * self._quota(self.gap, True)
            self._stage_end = self._base

    def _user(self, user_id):
        if not isinstance(user_id, Integral) or not 0 <= user_id < self.n_users:
            raise ValueError("LC-CLUB requires a user_id in [0, n_users)")
        return int(user_id)

    def _admit(self, user):
        # Compare current personal estimates. Edges stay fixed until the next stage.
        theta = self._A_inv[user] @ self._b[user]
        links = set()
        for other, adjacent in self.neighbors.items():
            delta = theta - self._A_inv[other] @ self._b[other]
            if delta @ delta <= self.gap**2 / 4:
                links.add(other)
                adjacent.add(user)
        self.neighbors[user] = links

    def _provisional_pool(self, user):
        # Only a still-uncertified arrival can add a link. Its peer may be certified.
        links = self.provisional_neighbors.get(user)
        slack = self.gap - self._radii[user]
        if slack <= 0:
            return links
        theta = self._A_inv[user] @ self._b[user]
        for uid in np.flatnonzero((self.counts > 0) & (self._radii < slack)):
            other = int(uid)
            if other == user or (links and other in links):
                continue
            delta = theta - self._A_inv[other] @ self._b[other]
            if delta @ delta < (slack - self._radii[other]) ** 2:
                links = self.provisional_neighbors.setdefault(user, set())
                links.add(other)
                self.provisional_neighbors.setdefault(other, set()).add(user)
        return links

    def _advance_stage(self):
        # Stage s starts on the decision AFTER the previous stage's last update.
        self.stage += 1
        self._stage_end += self._base * 8**self.stage
        self.gap = self.initial_gap * 2 ** (-self.stage / 2)
        self.quota = self._quota(self.gap, False)
        self.neighbors.clear()
        for user in np.flatnonzero(self.counts >= self.quota):
            self._admit(int(user))

    def select_action(self, context, available_actions=None, user_id=None, **kwargs):
        user = self._user(user_id)
        actions = self._resolve_context_actions(context, available_actions)
        while self.phase and self.t >= self._stage_end:
            self._advance_stage()
        if self.uniform and user not in self.neighbors:
            return int(self._rng.choice(actions))
        self._ensure_user(user)
        links = self.neighbors.get(user)
        if self.pairwise and links is None:
            links = self._provisional_pool(user)
        if links:
            # One ridge term for the entire closed neighborhood. No transitive pooling.
            ids = sorted(links | {user})
            inverse = np.linalg.inv(np.eye(self.dim) + sum(self._gram.get(i, 0) for i in ids))
            theta = inverse @ sum(self._b[i] for i in ids)
            count = self.counts[ids].sum()
        else:
            inverse = self._A_inv[user]
            theta = inverse @ self._b[user]
            count = self.counts[user]
        beta = (
            np.sqrt(self.dim * np.log1p(count / self.dim) + 4 * np.log(self.t + 1) + np.log(2)) + 1
        )
        return single_ucb_action(context, actions, theta, inverse, beta, tie_rtol=1e-12)

    def update(self, context, action, reward, user_id=None, **info):
        user = self._user(user_id)
        features = np.asarray(context, dtype=np.float64)
        super().update(features, action, reward, user_id=user)
        x = features[action] if features.ndim == 2 else features
        if user not in self._gram:
            self._gram[user] = np.zeros((self.dim, self.dim))
        self._gram[user] += np.outer(x, x)
        self.t += 1
        self.counts[user] += 1
        if self.pairwise and len(self.neighbors) < self.n_users:
            self._radii[user] = self._radius(self.counts[user])
        if user not in self.neighbors and self.counts[user] >= self.quota:
            self._admit(user)
