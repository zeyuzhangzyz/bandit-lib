"""
CNN network architectures shared by CNN-UCB, CNN-TS, CNN-Epsilon agents.

Faithful reimplementation of CNN-UCB/cnn_class.py:
  - CNN_2d: Conv2d(in_ch→32, k=3, p=1) → MaxPool → Conv2d(32→64, k=3, p=1) → MaxPool → FC → FC(1)
  - CNN_1d: Conv1d(1→32, kernel_s) → Conv1d(32→64, kernel_s) → Flatten → FC → FC(1)
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

    class _nn_stub:
        Module = object

    nn = _nn_stub()


class CNN_2d(nn.Module):
    def __init__(self, hidden: int, in_channel: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(hidden, 512)
        self.fc2 = nn.Linear(512, 1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "CNN_2d expects contexts of shape (n_arms, C, H, W); "
                f"got a tensor of shape {tuple(x.shape)}."
            )
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        if x.shape[1] != self.fc1.in_features:
            raise ValueError(
                f"CNN_2d: hidden={self.fc1.in_features}, but the flattened size "
                f"after the two pooling layers is {x.shape[1]} "
                f"(= 64 * (H // 4) * (W // 4) for H x W inputs). "
                f"Pass hidden={x.shape[1]}."
            )
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CNN_1d(nn.Module):
    def __init__(self, hidden: int, kernel_s: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=kernel_s)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=kernel_s)
        # hidden is the flattened dim after conv layers — user must set correctly,
        # or use CNN_1d.from_input_dim() for auto-calculation
        self.fc1 = nn.Linear(hidden, 64)
        self.fc2 = nn.Linear(64, 1)

    @classmethod
    def from_input_dim(cls, input_dim: int, kernel_s: int):
        """Auto-calculate hidden from input dimension."""
        after_conv1 = input_dim - kernel_s + 1
        after_conv2 = after_conv1 - kernel_s + 1
        hidden = 64 * after_conv2
        return cls(hidden, kernel_s)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
