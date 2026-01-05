# models/test_t2_models.py
"""
Type 2 – Overlapping scalar chains (priority behavior)
Tests scenarios where multiple fusion opportunities overlap, requiring priority decisions.

Supported ops: linear, relu, add (scalar), mul (scalar), flatten
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class T2Model1_OverlapAddMulRelu(nn.Module):
    """
    x -> +0.2 -> *1.5 -> ReLU
    Overlapping potential windows: (mul, relu) vs (add, mul, relu).
    Expected: 1 fusion group with 3 ops
    Tests priority-based fusion on pure elementwise chain
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.2
        h = h * 1.5
        h = F.relu(h)
        return h


class T2Model2_OverlapLongerChain(nn.Module):
    """
    x -> +0.8 -> *0.9 -> ReLU -> *1.1 -> ReLU
    Multiple scalar windows with two ReLUs.
    Expected: 1 fusion group with 5 ops
    Tests how priority handles multiple ReLU operations
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.8
        h = h * 0.9
        h = F.relu(h)
        h = h * 1.1
        h = F.relu(h)
        return h


class T2Model3_TwoReluWindows(nn.Module):
    """
    x -> *0.6 -> ReLU -> *1.4 -> ReLU -> +0.3
    Two relu-based windows in the chain.
    Expected: 1 fusion group with 5 ops
    Tests consecutive ReLU operations with multiplies
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * 0.6
        h = F.relu(h)
        h = h * 1.4
        h = F.relu(h)
        h = h + 0.3
        return h


class T2Model4_LinearOutputVsEltwise(nn.Module):
    """
    x -> Linear -> +0.4 -> ReLU -> *0.9
    Competing patterns around the linear anchor.
    Expected: 1 fusion group with 3 ops after linear
    Tests fusion after a non-elementwise operation
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        h = h + 0.4
        h = F.relu(h)
        h = h * 0.9
        return h


# Export list for this test category
T2_MODELS = [
    T2Model1_OverlapAddMulRelu,
    T2Model2_OverlapLongerChain,
    T2Model3_TwoReluWindows,
    T2Model4_LinearOutputVsEltwise,
]