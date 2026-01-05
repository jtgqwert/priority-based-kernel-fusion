# models/calibrated_mlp.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibratedLayer(nn.Module):
    """
    One layer:
        h = Linear(x)
        h = ReLU(h)
        h = a1 * h + c1
        h = ReLU(h)
        h = a2 * h + c2

    That's 6 elementwise ops per layer:
        relu, mul, add, relu, mul, add
    All of these are fuseable in your IR.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

        # Fixed scalars so FX sees literal constants (no get_attr needed)
        self.a1 = 1.0
        self.c1 = 0.0
        self.a2 = 1.0
        self.c2 = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        h = F.relu(h)
        h = h * self.a1
        h = h + self.c1
        h = F.relu(h)
        h = h * self.a2
        h = h + self.c2
        return h


class DeepCalibratedMLP(nn.Module):
    """
    A realistic-ish deep MLP for tabular / CTR / regression tasks.

    Input: [B, in_dim]
    Stack L calibrated layers:
        each adds a 6-op elementwise chain after a Linear.
    """
    def __init__(self, in_dim: int = 128, hidden_dim: int = 128, depth: int = 4, out_dim: int = 1):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            CalibratedLayer(hidden_dim) for _ in range(depth)
        ])
        self.output = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input(x)
        for layer in self.layers:
            h = layer(h)
        return self.output(h)

