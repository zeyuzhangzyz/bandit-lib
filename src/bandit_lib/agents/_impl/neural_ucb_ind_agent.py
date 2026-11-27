"""NeuralUCB-ind: per-user independent NeuralUCB.

Each user keeps a private reward network, gradient-covariance diagonal,
and (context, reward) buffer.  On the first visit of a user the network
is materialised lazily with fresh parameters.

Caveat: with sparse user arrivals (e.g. T/n_users ~ 2) per-user training
degenerates — informative as an ablation against shared ``neural_ucb``.

The confidence width is ``sqrt(sum(lam * nu * g**2 / U))`` with ``U``
initialised to ``lam * I``, as in ``neural_ucb``.  Each user's network is
retrained after every ``train_every``-th update of that user (default 10).
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent
from .neural_ucb_agent import TORCH_AVAILABLE, _get_device, _RewardNetwork

if TORCH_AVAILABLE:
    import torch
    import torch.optim as optim


class NeuralUCBIndAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 0,
        hidden: int = 64,
        lam: float = 0.1,
        nu: float = 0.01,
        lr: float = 0.01,
        train_every: int = 10,
        train_iters_cap: int = 200,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("NeuralUCB-ind requires PyTorch. pip install torch")
        super().__init__(
            n_arms,
            dim,
            hidden=hidden,
            lam=lam,
            nu=nu,
            n_users=n_users,
            **kwargs,
        )
        self._hidden = hidden
        self._lam = lam
        self._nu = nu
        self._lr = lr
        self._train_every = train_every
        self._train_iters_cap = train_iters_cap
        self._device = _get_device()
        self.n_users = int(n_users)

        self._nets: Dict[int, _RewardNetwork] = {}
        self._U: Dict[int, "torch.Tensor"] = {}
        self._ctx_buf: Dict[int, List["torch.Tensor"]] = {}
        self._r_buf: Dict[int, List[float]] = {}
        self._t: Dict[int, int] = {}
        self._total_param: Optional[int] = None
        self._prior_state: Optional[Dict[str, "torch.Tensor"]] = None
        self._prior_U: Optional["torch.Tensor"] = None

    def load_prior(self, state_dict, U=None) -> None:
        """Cache a prior to seed every (future) per-user network and U."""
        self._prior_state = {k: v.detach().clone() for k, v in state_dict.items()}
        if U is not None:
            U_t = U if isinstance(U, torch.Tensor) else torch.tensor(U)
            self._prior_U = U_t.detach().clone().float()
        else:
            self._prior_U = None
        self._nets.clear()
        self._U.clear()
        self._ctx_buf.clear()
        self._r_buf.clear()
        self._t.clear()
        self._total_param = None

    def _ensure_user(self, uid: int) -> None:
        if uid in self._nets:
            return
        with self._torch_rng_context():
            net = _RewardNetwork(self.dim, self._hidden).to(self._device)
        if self._prior_state is not None:
            net.load_state_dict(self._prior_state)
        self._nets[uid] = net
        if self._total_param is None:
            self._total_param = sum(
                p.numel() for p in net.parameters() if p.requires_grad
            )
        if self._prior_U is not None:
            self._U[uid] = self._prior_U.to(self._device).clone()
        else:
            self._U[uid] = self._lam * torch.ones(self._total_param, device=self._device)
        self._ctx_buf[uid] = []
        self._r_buf[uid] = []
        self._t[uid] = 0

    def select_action(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        user_id: Optional[int] = None,
        **kwargs: Any,
    ) -> int:
        if user_id is None:
            raise ValueError("NeuralUCB-ind requires user_id.")
        uid = int(user_id)
        self._ensure_user(uid)
        arms, ctx = self._resolve_action_context(context, available_actions)
        ctx_t = torch.from_numpy(ctx).float().to(self._device)
        net = self._nets[uid]
        U = self._U[uid]
        mu = net(ctx_t)

        best_arm, best_score = arms[0], -np.inf
        for i, a in enumerate(arms):
            net.zero_grad()
            mu[i].backward(retain_graph=True)
            g = torch.cat([p.grad.flatten().detach() for p in net.parameters()])
            sigma = torch.sqrt(torch.sum(self._lam * self._nu * g * g / U))
            score = mu[i].item() + sigma.item()
            if score > best_score:
                best_score = score
                best_arm = a

        net.zero_grad()
        chosen = list(arms).index(best_arm)
        mu[chosen].backward(retain_graph=True)
        g = torch.cat([p.grad.flatten().detach() for p in net.parameters()])
        U += g * g
        return int(best_arm)

    def update(
        self,
        context: np.ndarray,
        action: int,
        reward: float,
        user_id: Optional[int] = None,
        **info: Any,
    ) -> None:
        if user_id is None:
            raise ValueError("NeuralUCB-ind requires user_id.")
        uid = int(user_id)
        self._ensure_user(uid)
        x = context[action] if context.ndim == 2 else context
        self._ctx_buf[uid].append(
            torch.from_numpy(x.reshape(1, -1)).float()
        )
        self._r_buf[uid].append(float(reward))
        self._t[uid] += 1
        if self._t[uid] % self._train_every == 0:
            self._retrain(uid)

    def _retrain(self, uid: int) -> None:
        ctx_list = self._ctx_buf[uid]
        r_list = self._r_buf[uid]
        if not ctx_list:
            return
        net = self._nets[uid]
        optimizer = optim.SGD(net.parameters(), lr=self._lr)
        length = len(r_list)
        idx = np.arange(length)
        self._rng.shuffle(idx)
        cnt = 0
        while True:
            batch_loss = 0.0
            for j in idx:
                c = ctx_list[j].to(self._device)
                r = r_list[j]
                optimizer.zero_grad()
                delta = net(c) - r
                loss = delta * delta
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= self._train_iters_cap:
                    return
            if batch_loss / length <= 1e-3:
                return

    def reset(self) -> None:
        self._reset_rng()
        self._reset_torch_rng()
        self._nets.clear()
        self._U.clear()
        self._ctx_buf.clear()
        self._r_buf.clear()
        self._t.clear()
        self._total_param = None
