"""
EE-Net agent — Exploitation-Exploration Neural Network — self-contained.

Faithful reimplementation of the official code from:
    EE-Net-ICLR-2022/EENet.py + EENet-ICLR-2022/EENetClass.py

Reference:
    Ban et al., "EE-Net: Exploitation-Exploration Neural Networks in
    Contextual Bandits", ICLR 2022.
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


# ── Network structures (matching EENetClass.py) ──────────────────────


class _ExploitNet(nn.Module):
    """Network_exploitation: Linear → ReLU → Linear(1)."""

    def __init__(self, dim: int, hidden: int = 100):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.activate = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.fc2(self.activate(self.fc1(x)))


class _ExploreNet(nn.Module):
    """Network_exploration: Conv1d → Flatten → Linear(100) → ReLU → Linear(1).

    Official uses Conv1d(1, channels, kernel_size, stride) on gradient input.
    When input_dim is smaller than kernel_size, we adaptively reduce them.
    """

    def __init__(self, input_dim: int, kernel_size: int = 100, stride: int = 50, channels: int = 1):
        super().__init__()
        # Adapt kernel/stride for small input dimensions
        if input_dim < kernel_size:
            kernel_size = max(input_dim, 1)
            stride = max(kernel_size // 2, 1)
        self.conv1 = nn.Conv1d(1, channels, kernel_size=kernel_size, stride=stride)
        num_dim = int(((input_dim - kernel_size) / stride + 1) * channels)
        if num_dim < 1:
            num_dim = 1
        self.fc1 = nn.Linear(num_dim, 100)
        self.fc2 = nn.Linear(100, 1)
        self.activate = nn.ReLU()

    def forward(self, x):
        # x shape: (batch, 1, grad_dim)
        x = self.conv1(x)
        x = torch.flatten(x, 1)
        x = self.activate(self.fc1(x))
        x = self.fc2(x)
        return x


class _DecisionMakerNet(nn.Module):
    """Network_decision_maker: Linear(dim→hidden) → ReLU → Linear(1)."""

    def __init__(self, dim: int = 2, hidden: int = 20):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.activate = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.fc2(self.activate(self.fc1(x)))


# ── Gradient aggregation (replacing skimage.measure.block_reduce) ────


def _block_reduce_mean(arr: np.ndarray, pool_step_size: int) -> np.ndarray:
    """Equivalent to block_reduce(arr, (1, pool_step_size), np.mean).

    arr shape: (n_arms, total_param) → output: (n_arms, ceil(total_param/pool_step_size))
    """
    n, d = arr.shape
    pad = (-d) % pool_step_size
    if pad > 0:
        arr = np.concatenate([arr, np.zeros((n, pad))], axis=1)
    return arr.reshape(n, -1, pool_step_size).mean(axis=2)


# ── Agent ─────────────────────────────────────────────────────────────


class EENetAgent(LegacyBanditAgent):
    """EE-Net agent faithful to official EE-Net-ICLR-2022 implementation.

    Parameters match the official ``EE_Net.__init__`` signature.
    """

    def __init__(
        self,
        n_arms: int,
        dim: int,
        hidden: int = 100,
        pool_step_size: int = 50,
        lr_exploit: float = 0.01,
        lr_explore: float = 0.001,
        lr_decision: float = 0.01,
        neural_decision_maker: bool = False,
        train_every: int = 10,
        train_thresh: int = 0,
        **kwargs: Any,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("EENet requires PyTorch. pip install torch")
        super().__init__(n_arms, dim, hidden=hidden, **kwargs)
        self._device = _get_device()
        self._hidden = hidden
        self._pool_step_size = pool_step_size
        self._lr_exploit = lr_exploit
        self._lr_explore = lr_explore
        self._lr_decision = lr_decision
        self._neural_decision_maker = neural_decision_maker
        self._train_every = train_every
        self._train_thresh = train_thresh

        with self._torch_rng_context():
            # f_1: exploitation network
            self._exploit_net = _ExploitNet(dim, hidden).to(self._device)
            self._total_param = sum(
                p.numel() for p in self._exploit_net.parameters() if p.requires_grad
            )

            # f_2: exploration network (Conv1d-based)
            self._explore_dim = self._total_param // pool_step_size + 1
            self._explore_net = _ExploreNet(self._explore_dim).to(self._device)

            # f_3: decision maker (optional)
            self._decision_net = _DecisionMakerNet(dim=2, hidden=20).to(self._device)

        # Storage — matching official Exploitation / Exploration / Decision_maker
        self._exploit_contexts: list = []
        self._exploit_rewards: list = []
        self._explore_contexts: list = []  # pooled gradients as tensors
        self._explore_rewards: list = []
        self._decision_contexts: list = []
        self._decision_rewards: list = []

        # State for predict→update handoff
        self._last_exploit_scores: Optional[np.ndarray] = None
        self._last_grad_list: Optional[np.ndarray] = None
        self._last_explore_scores: Optional[np.ndarray] = None
        self._last_ee_scores: Optional[np.ndarray] = None
        self._last_arm_select: int = 0
        self._t: int = 0

    # ── select_action (= official predict) ──────────────────────────

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms, ctx = self._resolve_action_context(context, available_actions)

        # f_1: exploitation output + gradients
        tensor = torch.from_numpy(ctx).float().to(self._device)
        results = self._exploit_net(tensor)
        g_list = []
        res_list = []
        for fx in results:
            self._exploit_net.zero_grad()
            fx.backward(retain_graph=True)
            g = torch.cat([p.grad.flatten().detach() for p in self._exploit_net.parameters()])
            g_list.append(g.cpu().numpy())
            res_list.append([fx.item()])
        exploit_scores = np.array(res_list)  # (n_arms, 1)
        grad_array = np.array(g_list)  # (n_arms, total_param)

        # Gradient aggregation (= block_reduce)
        grad_pooled = _block_reduce_mean(grad_array, self._pool_step_size)

        # f_2: exploration output
        grad_tensor = torch.from_numpy(grad_pooled).float().to(self._device)
        grad_tensor = grad_tensor.unsqueeze(1)  # (n_arms, 1, grad_dim)
        with torch.no_grad():
            explore_scores = self._explore_net(grad_tensor).cpu().numpy()  # (n_arms, 1)

        # ee_scores for f_3
        ee_scores = np.concatenate((exploit_scores, explore_scores), axis=1)  # (n_arms, 2)

        if self._neural_decision_maker and self._t > 500:
            ee_tensor = torch.from_numpy(ee_scores).float().to(self._device)
            with torch.no_grad():
                decision_out = self._decision_net(ee_tensor).cpu().numpy().flatten()
            arm_idx = int(np.argmax(decision_out))
        else:
            f_2_weight = 0.1
            if self._t > 1000:
                f_2_weight = 0.01
            combined = exploit_scores + f_2_weight * (explore_scores - 1.0)
            arm_idx = int(np.argmax(combined.flatten()))

        # Cache for update()
        self._last_exploit_scores = exploit_scores
        self._last_grad_list = grad_pooled
        self._last_explore_scores = explore_scores
        self._last_ee_scores = ee_scores
        self._last_arm_select = arm_idx

        return int(arms[arm_idx])

    # ── update (= official update) ──────────────────────────────────

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        if context.ndim == 2:
            x = context[action]
        else:
            x = context

        arm_idx = self._last_arm_select

        # f_1 update
        self._exploit_contexts.append(torch.from_numpy(x.reshape(1, -1)).float())
        self._exploit_rewards.append(reward)

        # f_2 update: exploration target = (reward - f_1_predict) + 1.0
        f_1_predict = self._last_exploit_scores[arm_idx][0]
        r_2 = (reward - f_1_predict) + 1.0
        grad_selected = self._last_grad_list[arm_idx]
        grad_tensor = torch.from_numpy(grad_selected).float().to(self._device)
        grad_tensor = grad_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, grad_dim)
        self._explore_contexts.append(grad_tensor)
        self._explore_rewards.append(r_2)

        # Additional exploration sampling (official: when t<1000 and reward==0)
        if self._t < 1000 and reward == 0:
            for i, g in enumerate(self._last_grad_list):
                if i != arm_idx:
                    c = 1.2
                    g_tensor = torch.from_numpy(g).float().to(self._device)
                    g_tensor = g_tensor.unsqueeze(0).unsqueeze(0)
                    self._explore_contexts.append(g_tensor)
                    self._explore_rewards.append(c)

        # f_3 update
        if self._last_ee_scores is not None:
            ee_selected = self._last_ee_scores[arm_idx]
            self._decision_contexts.append(torch.from_numpy(ee_selected.reshape(1, -1)).float())
            self._decision_rewards.append(float(reward))

        self._t += 1
        if self._should_train():
            self._train_all()

    def _should_train(self) -> bool:
        if self._train_thresh > 0:
            interval = 10 if self._t < self._train_thresh else 100
            return self._t % interval == 0
        return self._t % self._train_every == 0

    # ── training (= official train) ─────────────────────────────────

    def _train_all(self) -> None:
        self._train_exploit()
        self._train_explore()
        if self._neural_decision_maker:
            self._train_decision()

    def _train_exploit(self) -> None:
        """SGD, convergence-based, max 2000 iters (matching official)."""
        if not self._exploit_contexts:
            return
        optimizer = optim.SGD(self._exploit_net.parameters(), lr=self._lr_exploit)
        length = len(self._exploit_rewards)
        index = np.arange(length)
        self._rng.shuffle(index)
        cnt = 0
        while True:
            batch_loss = 0.0
            for idx in index:
                c = self._exploit_contexts[idx].to(self._device)
                r = self._exploit_rewards[idx]
                optimizer.zero_grad()
                loss = (self._exploit_net(c) - r) ** 2
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= 2000:
                    return
            if batch_loss / length <= 1e-3:
                return

    def _train_explore(self) -> None:
        """Adam + weight_decay, convergence-based, max 2000 iters (matching official)."""
        if not self._explore_contexts:
            return
        optimizer = optim.Adam(
            self._explore_net.parameters(), lr=self._lr_explore, weight_decay=0.0001
        )
        length = len(self._explore_rewards)
        index = np.arange(length)
        self._rng.shuffle(index)
        cnt = 0
        while True:
            batch_loss = 0.0
            for idx in index:
                c = self._explore_contexts[idx].to(self._device)
                r = self._explore_rewards[idx]
                optimizer.zero_grad()
                delta = self._explore_net(c) - r
                loss = delta * delta
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= 2000:
                    return
            if batch_loss / length <= 2e-3:
                return

    def _train_decision(self) -> None:
        """Adam, convergence-based, max 1000 iters (matching official)."""
        if not self._decision_contexts:
            return
        optimizer = optim.Adam(self._decision_net.parameters(), lr=self._lr_decision)
        length = len(self._decision_rewards)
        index = np.arange(length)
        self._rng.shuffle(index)
        cnt = 0
        while True:
            batch_loss = 0.0
            for idx in index:
                c = self._decision_contexts[idx].to(self._device)
                r = self._decision_rewards[idx]
                optimizer.zero_grad()
                loss = (self._decision_net(c) - r) ** 2
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                cnt += 1
                if cnt >= 1000:
                    return
            if batch_loss / length <= 1e-3:
                return

    # ── reset ────────────────────────────────────────────────────────

    def reset(self) -> None:
        self._reset_rng()
        self._reset_torch_rng()
        with self._torch_rng_context():
            self._exploit_net = _ExploitNet(self.dim, self._hidden).to(self._device)
            self._total_param = sum(
                p.numel() for p in self._exploit_net.parameters() if p.requires_grad
            )
            self._explore_dim = self._total_param // self._pool_step_size + 1
            self._explore_net = _ExploreNet(self._explore_dim).to(self._device)
            self._decision_net = _DecisionMakerNet(dim=2, hidden=20).to(self._device)
        self._exploit_contexts = []
        self._exploit_rewards = []
        self._explore_contexts = []
        self._explore_rewards = []
        self._decision_contexts = []
        self._decision_rewards = []
        self._last_exploit_scores = None
        self._last_grad_list = None
        self._last_explore_scores = None
        self._last_ee_scores = None
        self._last_arm_select = 0
        self._t = 0
