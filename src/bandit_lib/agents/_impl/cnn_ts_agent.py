"""
CNN-TS agent — CNN-based Thompson Sampling — self-contained.

Faithful reimplementation of the official code from:
    CNN-UCB/cnn-ts.py + CNN-UCB/cnn_class.py

Reference:
    Ban et al., CNN-based Thompson Sampling variant.
"""

from typing import Any, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent

try:
    import torch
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


def _flatten_grads(tensor_tuple, device):
    """Flatten a tuple of gradient tensors into a single vector."""
    T = torch.tensor([], device=device)
    for element in tensor_tuple:
        T = torch.cat([T, element.to(device).flatten()])
    return T


class CNNTSAgent(LegacyBanditAgent):
    """CNN-TS matching official CNN_TS implementation.

    Uses CNN_2d or CNN_1d backbone with Thompson Sampling exploration.
    Gradients entering the design are scaled by ``1 / sqrt(m)``, with ``m``
    the width parameter of the reference (``m=100`` there, independent of
    ``hidden``).  The design is a diagonal updated elementwise,
    ``Design += g * g``; the reference writes ``torch.matmul(g, g.T)`` on a
    1-D ``g``, which adds the scalar ``||g||**2`` to every diagonal entry and
    so makes every arm's width shrink at the same rate.  We keep the
    elementwise diagonal update, which is the diagonal approximation of
    ``g g^T`` that NeuralTS describes.

    With ``if_2d=True`` ``hidden`` must equal ``64 * (H // 4) * (W // 4)``.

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
        reg: float = 1.0,
        nu: float = 0.001,
        m: int = 100,
        if_2d: bool = True,
        kernel_s: int = 2,
        lr: float = 0.001,
        max_train_iters: int = 5000,
        train_every: int = 10,
        train_thresh: int = 0,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("CNN-TS requires PyTorch. pip install torch")
        super().__init__(n_arms, dim, hidden=hidden, **kwargs)
        self._device = _get_device()
        self._hidden = hidden
        self._in_channel = in_channel
        self._nu = nu
        self._m = int(m)
        self._if_2d = if_2d
        self._kernel_s = kernel_s
        self._lr = lr
        self._max_train_iters = max_train_iters
        self._train_every = train_every
        self._train_thresh = train_thresh

        with self._torch_rng_context():
            if if_2d:
                self._estimator = CNN_2d(hidden, in_channel).to(self._device)
            else:
                self._estimator = CNN_1d.from_input_dim(dim, kernel_s).to(self._device)

        self._optimizer = optim.SGD(self._estimator.parameters(), lr=lr)
        self._total_param = sum(p.numel() for p in self._estimator.parameters() if p.requires_grad)
        self._Design = torch.ones(self._total_param, device=self._device)
        self._context_list: list = []
        self._rewards: list = []
        self._t: int = 1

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
        mu = self._estimator(tensor)
        estimated_rewards = []

        for f in mu:
            self._estimator.zero_grad()
            f.backward(retain_graph=True)
            g = torch.cat([p.grad.flatten().detach() for p in self._estimator.parameters()])
            sigma2 = g * g / self._Design
            sigma = torch.sqrt(torch.sum(sigma2)) * self._nu
            # Keep sigma as tensor for torch.normal compatibility
            sigma = torch.clamp(sigma, min=1e-8)
            sample = torch.normal(
                mean=f.item(), std=sigma, generator=self._torch_generator(self._device)
            )
            estimated_rewards.append(sample.item())

        arm_idx = int(np.argmax(estimated_rewards))
        return int(arms[arm_idx])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        if context.ndim >= 2:
            x = context[action]
        else:
            x = context

        tensor = torch.from_numpy(x).float()
        con = tensor.unsqueeze(0)
        if not self._if_2d and con.ndim == 2:
            con = con.unsqueeze(1)
        self._context_list.append(con)
        self._rewards.append(reward)

        # Diagonal design, updated elementwise with (g / sqrt(m))**2.  The
        # reference's torch.matmul(g, g.T) on a 1-D g adds the scalar ||g||^2
        # to every entry instead; see the class docstring.
        f_t = self._estimator(con.to(self._device))
        g = torch.autograd.grad(outputs=f_t, inputs=self._estimator.parameters())
        g = _flatten_grads(g, self._device)
        g = g / np.sqrt(self._m)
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
        """Convergence-based training matching official CNN_TS.train()."""
        if not self._rewards:
            return
        length = len(self._rewards)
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
                if cnt >= self._max_train_iters:
                    return
            if batch_loss / length <= 1e-3:
                return

    def reset(self) -> None:
        self._reset_rng()
        self._reset_torch_rng()
        with self._torch_rng_context():
            if self._if_2d:
                self._estimator = CNN_2d(self._hidden, self._in_channel).to(self._device)
            else:
                self._estimator = CNN_1d.from_input_dim(self.dim, self._kernel_s).to(self._device)
        self._optimizer = optim.SGD(self._estimator.parameters(), lr=self._lr)
        self._total_param = sum(p.numel() for p in self._estimator.parameters() if p.requires_grad)
        self._Design = torch.ones(self._total_param, device=self._device)
        self._context_list = []
        self._rewards = []
        self._t = 1
