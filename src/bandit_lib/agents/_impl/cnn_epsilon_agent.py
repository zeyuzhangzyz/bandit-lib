"""
CNN-Epsilon agent — CNN-based epsilon-greedy — self-contained.

Faithful reimplementation of the official code from:
    CNN-UCB/cnn-epsilon.py + CNN-UCB/cnn_class.py

Reference:
    Ban et al., CNN-based epsilon-greedy baseline.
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

from ._cnn_networks import CNN_1d, CNN_2d


def _get_device():
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class CNNEpsilonAgent(LegacyBanditAgent):
    """CNN-Epsilon matching official Neural_epsilon (CNN variant) implementation.

    Simple epsilon-greedy with CNN backbone.  With ``if_2d=True`` contexts
    have shape ``(n_arms, C, H, W)`` and ``hidden`` must equal
    ``64 * (H // 4) * (W // 4)``.

    Training schedule: retrained after every ``train_every``-th update
    (default 10); with ``train_thresh > 0`` every 10 updates until
    ``train_thresh`` and every 100 afterwards.  The reference script retrains
    at ``t % 10 == 0`` for ``t < 1000`` and ``t % 100 == 0`` afterwards.
    """

    def __init__(
        self,
        n_arms: int,
        dim: int,
        hidden: int = 100,
        in_channel: int = 1,
        p: float = 0.1,
        if_2d: bool = True,
        kernel_s: int = 2,
        lr: float = 0.001,
        max_train_iters: int = 5000,
        train_every: int = 10,
        train_thresh: int = 0,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("CNN-Epsilon requires PyTorch. pip install torch")
        super().__init__(n_arms, dim, hidden=hidden, **kwargs)
        self._device = _get_device()
        self._hidden = hidden
        self._in_channel = in_channel
        self._p = p
        self._if_2d = if_2d
        self._kernel_s = kernel_s
        self._lr = lr
        self._max_train_iters = max_train_iters
        self._train_every = train_every
        self._train_thresh = train_thresh

        with self._torch_rng_context():
            if if_2d:
                self._func = CNN_2d(hidden, in_channel).to(self._device)
            else:
                self._func = CNN_1d.from_input_dim(dim, kernel_s).to(self._device)

        self._loss_fn = nn.MSELoss()
        self._context_list: list = []
        self._reward_list: list = []
        self._t: int = 0

    def _prepare_context(self, context: np.ndarray) -> "torch.Tensor":
        tensor = torch.from_numpy(context).float()
        if not self._if_2d and tensor.ndim == 2:
            tensor = tensor.unsqueeze(1)
        return tensor.to(self._device)

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms, ctx = self._resolve_action_context(context, available_actions)

        tensor = self._prepare_context(ctx)
        with torch.no_grad():
            mu = self._func(tensor)
        res = mu.cpu().numpy().flatten()

        epsilon = self._rng.binomial(1, self._p)
        if epsilon:
            arm_idx = self._rng.choice(len(arms))
        else:
            arm_idx = int(np.argmax(res))

        return int(arms[arm_idx])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        if context.ndim >= 2:
            x = context[action]
        else:
            x = context

        tensor = torch.from_numpy(x).float()
        if self._if_2d:
            if tensor.ndim < 4:
                con = tensor.unsqueeze(0)
            else:
                con = tensor
        else:
            con = tensor.unsqueeze(0)
            if con.ndim == 2:
                con = con.unsqueeze(1)

        self._context_list.append(con)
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
        """SGD, convergence-based, matching official cnn-epsilon.py."""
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
                r_t = torch.tensor([r]).float().to(self._device)
                optimizer.zero_grad()
                output = self._func(c)
                loss = self._loss_fn(output, r_t)
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= self._max_train_iters:
                    return
            if batch_loss / length <= 0.001:
                return

    def reset(self) -> None:
        self._reset_rng()
        self._reset_torch_rng()
        with self._torch_rng_context():
            if self._if_2d:
                self._func = CNN_2d(self._hidden, self._in_channel).to(self._device)
            else:
                self._func = CNN_1d.from_input_dim(self.dim, self._kernel_s).to(self._device)
        self._context_list = []
        self._reward_list = []
        self._t = 0
