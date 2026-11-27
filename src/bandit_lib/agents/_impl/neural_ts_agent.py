"""
NeuralTS agent — Neural Thompson Sampling — self-contained.

Faithful reimplementation of the official code from:
    CNN-UCB/neuralTS.py

Reference:
    Zhang et al., "Neural Thompson Sampling", ICLR 2021.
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


class _Network(nn.Module):
    def __init__(self, dim: int, hidden_size: int = 100):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_size)
        self.activate = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.fc2(self.activate(self.fc1(x)))


class NeuralTSAgent(LegacyBanditAgent):
    """Neural Thompson Sampling matching official NeuralTS implementation.

    Key differences from NeuralUCB:
    - Uses Thompson Sampling (samples from Normal(f(x), sigma)) instead of UCB
    - Diagonal design updated elementwise with (g / sqrt(m))**2, m = hidden.
      The reference writes ``torch.matmul(g, g.T)`` on a 1-D ``g``, which adds
      the scalar ``||g||**2`` to every diagonal entry, so all coordinates (and
      all arms' widths) shrink at the same rate.  We keep the elementwise
      update, the diagonal approximation of ``g g^T`` that NeuralTS describes.
    - Uses torch.autograd.grad() for gradient computation
    - Adam optimizer with lr=1e-4
    """

    def __init__(
        self,
        n_arms: int,
        dim: int,
        hidden: int = 100,
        reg: float = 1.0,
        nu: float = 0.1,
        lr: float = 1e-4,
        train_every: int = 10,
        train_thresh: int = 0,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("NeuralTS requires PyTorch. pip install torch")
        super().__init__(n_arms, dim, hidden=hidden, reg=reg, nu=nu, **kwargs)
        self._device = _get_device()
        self._hidden = hidden
        self._nu = nu
        self._lr = lr
        self._train_every = train_every
        self._train_thresh = train_thresh

        with self._torch_rng_context():
            self._estimator = _Network(dim, hidden_size=hidden).to(self._device)
        self._optimizer = optim.Adam(self._estimator.parameters(), lr=lr)
        self._total_param = sum(p.numel() for p in self._estimator.parameters() if p.requires_grad)
        self._Design = torch.ones(self._total_param, device=self._device)
        self._context_list: list = []
        self._rewards: list = []
        self._t: int = 1

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms, ctx = self._resolve_action_context(context, available_actions)

        features = torch.from_numpy(ctx).float().to(self._device)
        estimated_rewards = []

        for k in range(len(arms)):
            f = self._estimator(features[k])
            # Use autograd.grad (matching official)
            g = torch.autograd.grad(outputs=f, inputs=self._estimator.parameters())
            g = torch.cat([gi.flatten().detach() for gi in g])

            sigma2 = g * g / self._Design
            sigma = torch.sqrt(torch.sum(sigma2)) * self._nu
            # Keep sigma as tensor for torch.normal compatibility
            sample = torch.normal(
                mean=f.item(),
                std=sigma,
                generator=self._torch_generator(self._device),
            )
            estimated_rewards.append(sample.item())

        arm_idx = int(np.argmax(estimated_rewards))
        return int(arms[arm_idx])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        if context.ndim == 2:
            x = context[action]
        else:
            x = context

        self._context_list.append(torch.from_numpy(x.reshape(1, -1)).float())
        self._rewards.append(reward)

        # Diagonal design, updated elementwise with (g / sqrt(m))**2.  The
        # reference's torch.matmul(g, g.T) on a 1-D g adds ||g||^2 to every
        # entry instead; see the class docstring.
        new_context = torch.from_numpy(x.reshape(1, -1)).float().to(self._device)
        f_t = self._estimator(new_context)
        g = torch.autograd.grad(outputs=f_t, inputs=self._estimator.parameters())
        g = torch.cat([gi.flatten().detach() for gi in g])
        g = g / np.sqrt(self._hidden)
        self._Design += (g * g).to(self._device)
        self._t += 1

        if self._should_train():
            self._train()

    def _should_train(self) -> bool:
        if self._train_thresh > 0:
            interval = 10 if self._t < self._train_thresh else 100
            return self._t % interval == 0
        return self._t % self._train_every == 0

    def _train(self) -> None:
        """Convergence-based training matching official NeuralTS.train()."""
        length = len(self._rewards)
        if length == 0:
            return
        index = np.arange(length)
        self._rng.shuffle(index)
        cnt = 0
        while True:
            batch_loss = 0.0
            for idx in index:
                c = self._context_list[idx].to(self._device)
                r = self._rewards[idx]
                delta = self._estimator(c) - r
                loss = delta * delta
                self._optimizer.zero_grad()
                if self._t == 1:
                    loss.backward(retain_graph=True)
                else:
                    loss.backward()
                self._optimizer.step()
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
            self._estimator = _Network(self.dim, hidden_size=self._hidden).to(self._device)
        self._optimizer = optim.Adam(self._estimator.parameters(), lr=self._lr)
        self._total_param = sum(p.numel() for p in self._estimator.parameters() if p.requires_grad)
        self._Design = torch.ones(self._total_param, device=self._device)
        self._context_list = []
        self._rewards = []
        self._t = 1
