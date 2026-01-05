# models/test_t5_models.py
"""
Type 5 – Edge cases / stress patterns
Tests extreme cases like single operations, no fusion opportunities, and very long chains.

Supported ops: linear, relu, add (scalar), mul (scalar), flatten
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class T5Model1_SingleRelu(nn.Module):
    """
    x -> ReLU
    Single-elementwise op; tests 1-op fusion handling.
    Expected: No fusion (needs 2+ ops for a fusion group)
    Tests edge case of single operation
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x)


class T5Model2_OnlyLinear(nn.Module):
    """
    x -> Linear
    No fusible elementwise ops at all.
    Expected: No fusion (no elementwise operations)
    Tests model with no fusion opportunities
    """

    def __init__(self, in_features: int = 16, out_features: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class T5Model3_VeryLongChain(nn.Module):
    """
    x -> +0.1 -> ReLU -> +0.2 -> *1.1 -> ReLU -> *0.9 -> +0.3 -> ReLU
    Long scalar-based chain to stress fusion heuristics.
    Expected: 1 fusion group with 8 ops
    Tests how fusion handles very long chains
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.1
        h = F.relu(h)
        h = h + 0.2
        h = h * 1.1
        h = F.relu(h)
        h = h * 0.9
        h = h + 0.3
        h = F.relu(h)
        return h


class T5Model4_LinearEltwiseLinear(nn.Module):
    """
    x -> Linear1 -> +0.5 -> *1.2 -> ReLU -> Linear2
    Elementwise chain sandwiched between two linears.
    Expected: 1 fusion group with 3 ops (add, mul, relu between linears)
    Tests fusion bounded by non-fusible operations
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear1(x)
        h = h + 0.5
        h = h * 1.2
        h = F.relu(h)
        h = self.linear2(h)
        return h


# Export list for this test category
T5_MODELS = [
    T5Model1_SingleRelu,
    T5Model2_OnlyLinear,
    T5Model3_VeryLongChain,
    T5Model4_LinearEltwiseLinear,
]