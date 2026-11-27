"""
NeuralUCB agent — self-contained implementation.

Reference:
    Zhou et al., "Neural Contextual Bandits with UCB-based Exploration",
    ICML 2020.

The implementation follows ``neuralUCB.py`` (class ``NeuralUCBDiag``) of the
CNN-UCB repository (Ban et al.), not the original uclaml/NeuralUCB code:
diagonal gradient covariance ``U`` initialised to ``lam * I``, confidence
width ``sqrt(sum(lam * nu * g**2 / U))``, plain SGD without weight decay,
convergence-based retraining capped at 1000 steps.  The uclaml code uses the
same width but additionally trains with ``weight_decay=lam`` and retrains
after every round; neither is done here.  Defaults ``nu=0.01``, ``lam=0.1``
are those of the CNN-UCB run script.

Training schedule: the network is retrained after every ``train_every``-th
update (default 1).  With ``train_thresh > 0`` it is retrained every 10
updates until ``train_thresh`` and every 100 afterwards.  The reference
script retrains at rounds ``t % 10 == 0`` for ``t < 2000`` and ``t % 100 == 0``
afterwards (0-based ``t``, counted before the update).
"""

from typing import Any, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

    class _nn_stub:
        Module = object

    nn = _nn_stub()


def _get_device():
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class _RewardNetwork(nn.Module):
    def __init__(self, dim: int, hidden: int = 100):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.activate = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.fc2(self.activate(self.fc1(x)))


class NeuralUCBAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        hidden: int = 100,
        lam: float = 0.1,
        nu: float = 0.01,
        lr: float = 0.01,
        train_every: int = 1,
        train_thresh: int = 0,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("NeuralUCB requires PyTorch. pip install torch")
        super().__init__(n_arms, dim, hidden=hidden, lam=lam, nu=nu, **kwargs)
        self._hidden = hidden
        self._lam = lam
        self._nu = nu
        self._lr = lr
        self._train_every = train_every
        self._train_thresh = train_thresh
        self._device = _get_device()
        with self._torch_rng_context():
            self._func: nn.Module = _RewardNetwork(dim, hidden).to(self._device)
        self._total_param = sum(p.numel() for p in self._func.parameters() if p.requires_grad)
        self._U = lam * torch.ones(self._total_param, device=self._device)
        self._context_list: list = []
        self._reward_list: list = []
        self._t: int = 0

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms, ctx = self._resolve_action_context(context, available_actions)
        tensor = torch.from_numpy(ctx).float().to(self._device)
        mu = self._func(tensor)
        best_arm, best_score = arms[0], -np.inf
        for i, a in enumerate(arms):
            self._func.zero_grad()
            mu[i].backward(retain_graph=True)
            g = torch.cat([p.grad.flatten().detach() for p in self._func.parameters()])
            sigma2 = self._lam * self._nu * g * g / self._U
            sigma = torch.sqrt(torch.sum(sigma2))
            score = mu[i].item() + sigma.item()
            if score > best_score:
                best_score = score
                best_arm = a
        self._func.zero_grad()
        idx = list(arms).index(best_arm)
        mu[idx].backward(retain_graph=True)
        g = torch.cat([p.grad.flatten().detach() for p in self._func.parameters()])
        self._U += g * g
        return int(best_arm)

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        if context.ndim == 2:
            x = context[action]
        else:
            x = context
        self._context_list.append(torch.from_numpy(x.reshape(1, -1)).float())
        self._reward_list.append(reward)
        self._t += 1
        if self._should_train():
            self._retrain()

    def _should_train(self) -> bool:
        if self._train_thresh > 0:
            interval = 10 if self._t < self._train_thresh else 100
            return self._t % interval == 0
        return self._t % self._train_every == 0

    def _retrain(self) -> None:
        """Convergence-based training as in CNN-UCB ``NeuralUCBDiag.train()``."""
        if not self._context_list:
            return
        optimizer = optim.SGD(self._func.parameters(), lr=self._lr)
        length = len(self._reward_list)
        index = np.arange(length)
        self._rng.shuffle(index)
        cnt = 0
        while True:
            batch_loss = 0.0
            for idx in index:
                c = self._context_list[idx].to(self._device)
                r = self._reward_list[idx]
                optimizer.zero_grad()
                delta = self._func(c) - r
                loss = delta * delta
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= 1000:
                    return
            if batch_loss / length <= 1e-3:
                return

    def reset(self) -> None:
        self._reset_rng()
        self._reset_torch_rng()
        with self._torch_rng_context():
            self._func = _RewardNetwork(self.dim, self._hidden).to(self._device)
        self._total_param = sum(p.numel() for p in self._func.parameters() if p.requires_grad)
        self._U = self._lam * torch.ones(self._total_param, device=self._device)
        self._context_list = []
        self._reward_list = []
        self._t = 0

    def load_prior(self, state_dict, U=None) -> None:
        """Replace network weights (and optionally the diag grad-cov U).

        ``state_dict`` is a torch state dict matching ``_RewardNetwork``.
        ``U``, when given, is a 1D tensor of length n_params used as the new
        UCB precision diagonal.  When omitted, ``U`` stays at lam*I, so the
        agent has the prior weights but explores as if from scratch.
        """
        self._func.load_state_dict(state_dict)
        self._func.to(self._device)
        if U is not None:
            U_t = U if isinstance(U, torch.Tensor) else torch.tensor(U)
            U_t = U_t.float().to(self._device)
            if U_t.shape != self._U.shape:
                raise ValueError(f"U shape {tuple(U_t.shape)} != {tuple(self._U.shape)}")
            self._U = U_t.clone()
        self._context_list = []
        self._reward_list = []
        self._t = 0
