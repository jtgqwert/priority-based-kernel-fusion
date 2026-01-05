# models/test_t3_models.py
"""
Type 3 – Barriers / shape changes (flatten only)
Tests how fusion handles non-fusible barriers like flatten operations.

Supported ops: linear, relu, add (scalar), mul (scalar), flatten
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class T3Model1_FlattenBarrier(nn.Module):
    """
    x -> Linear -> ReLU -> flatten -> *1.2 -> ReLU
    `flatten` acts as non-fusible barrier between scalar chains.
    Expected: 2 separate fusion groups (before and after flatten)
    Group 1: relu after linear (size 1)
    Group 2: mul, relu after flatten (size 2)
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        h = F.relu(h)
        h = torch.flatten(h, 1)
        h = h * 1.2
        h = F.relu(h)
        return h


class T3Model2_LinearAfterFlatten(nn.Module):
    """
    x -> +0.9 -> flatten -> Linear -> ReLU
    Flatten breaks the chain, Linear starts a new segment.
    Expected: 1 fusion group before flatten (size 1: add)
    No fusion after linear (only 1 relu, needs 2+ ops)
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.9
        h = torch.flatten(h, 1)
        h = self.linear(h)
        h = F.relu(h)
        return h


class T3Model3_TwoFlattenBarriers(nn.Module):
    """
    x -> +0.1 -> flatten -> *1.3 -> flatten -> +0.6 -> ReLU
    Two non-fusible barriers: flatten operations.
    Expected: 3 separate single-op segments (no fusion, each chain is size 1)
    - add before first flatten
    - mul between flattens
    - add, relu after second flatten (size 2)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.1
        h = torch.flatten(h, 1)
        h = h * 1.3
        h = torch.flatten(h, 1)
        h = h + 0.6
        h = F.relu(h)
        return h


# Export list for this test category
T3_MODELS = [
    T3Model1_FlattenBarrier,
    T3Model2_LinearAfterFlatten,
    T3Model3_TwoFlattenBarriers,
]