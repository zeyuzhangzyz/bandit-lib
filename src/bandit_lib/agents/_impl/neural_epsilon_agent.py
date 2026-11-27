"""
Neural-Epsilon agent — Neural network with epsilon-greedy exploration — self-contained.

Faithful reimplementation of the official code from:
    CNN-UCB/neural-epsilon.py

Reference:
    Ban et al., baseline implementation for neural bandit comparisons.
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


class NeuralEpsilonAgent(LegacyBanditAgent):
    """Neural epsilon-greedy matching official Neural_epsilon implementation.

    Simple strategy: with probability p, pick random arm; otherwise argmax
    of network output.  No gradient/UCB computation during arm selection.
    """

    def __init__(
        self,
        n_arms: int,
        dim: int,
        hidden: int = 100,
        p: float = 0.1,
        lr: float = 1e-3,
        train_every: int = 10,
        max_train_iters: int = 10000,
        train_thresh: int = 0,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("NeuralEpsilon requires PyTorch. pip install torch")
        super().__init__(n_arms, dim, hidden=hidden, p=p, **kwargs)
        self._device = _get_device()
        self._hidden = hidden
        self._p = p
        self._lr = lr
        self._train_every = train_every
        self._max_train_iters = max_train_iters
        self._train_thresh = train_thresh

        with self._torch_rng_context():
            self._func = _Network(dim, hidden_size=hidden).to(self._device)
        self._context_list: list = []
        self._reward_list: list = []
        self._t: int = 0

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms, ctx = self._resolve_action_context(context, available_actions)

        tensor = torch.from_numpy(ctx).float().to(self._device)
        with torch.no_grad():
            mu = self._func(tensor)
        res = mu.cpu().numpy().flatten()

        # Epsilon-greedy (matching official: np.random.binomial(1, p))
        epsilon = self._rng.binomial(1, self._p)
        if epsilon:
            arm_idx = self._rng.choice(len(arms))
        else:
            arm_idx = int(np.argmax(res))

        return int(arms[arm_idx])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        if context.ndim == 2:
            x = context[action]
        else:
            x = context

        self._context_list.append(torch.from_numpy(x.reshape(1, -1)).float())
        self._reward_list.append(reward)
        self._t += 1

        if self._should_train():
            self._train()

    def _should_train(self) -> bool:
        if self._train_thresh > 0:
            interval = 10 if self._t < self._train_thresh else 100
            return self._t % interval == 0
        return self._t % self._train_every == 0

    def _train(self) -> None:
        """SGD, convergence-based, max max_train_iters (matching official)."""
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
                delta = self._func(c) - r
                loss = delta * delta
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= self._max_train_iters:
                    return
            if batch_loss / length <= 1e-3:
                return

    def reset(self) -> None:
        self._reset_rng()
        self._reset_torch_rng()
        with self._torch_rng_context():
            self._func = _Network(self.dim, hidden_size=self._hidden).to(self._device)
        self._context_list = []
        self._reward_list = []
        self._t = 0
