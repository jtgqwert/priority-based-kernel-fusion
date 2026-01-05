# models/test_t1_models.py
"""
Type 1 – Simple linear + elementwise chains
Tests basic fusion patterns with linear layers followed by elementwise operations.

Supported ops: linear, relu, add (scalar), mul (scalar), flatten
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class T1Model1_BasicLinearEltwise(nn.Module):
    """
    x -> Linear -> ReLU -> *2.0 -> +0.5
    Single maximal elementwise chain after a linear.
    Expected: 1 fusion group with 3 ops (relu, mul, add)
    """

    def __init__(self, in_features: int = 16, out_features: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        h = F.relu(h)
        h = h * 2.0
        h = h + 0.5
        return h


class T1Model2_TwoLinearSegments(nn.Module):
    """
    x -> Linear1 -> ReLU -> *0.5 -> +0.1 -> Linear2 -> ReLU -> +0.3
    Two separate linear anchors with scalar eltwise chains.
    Expected: 2 fusion groups
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear1(x)
        h = F.relu(h)
        h = h * 0.5
        h = h + 0.1
        h = self.linear2(h)
        h = F.relu(h)
        h = h + 0.3
        return h


class T1Model3_LongEltwiseChain(nn.Module):
    """
    x -> Linear -> +0.5 -> +1.25 -> *0.7 -> *1.3 -> ReLU
    Long scalar-based elementwise chain.
    Expected: 1 fusion group with 5 ops
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        h = h + 0.5
        h = h + 1.25
        h = h * 0.7
        h = h * 1.3
        h = F.relu(h)
        return h


# Export list for this test category
T1_MODELS = [
    T1Model1_BasicLinearEltwise,
    T1Model2_TwoLinearSegments,
    T1Model3_LongEltwiseChain,
]