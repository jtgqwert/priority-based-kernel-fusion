# models/test_t4_models.py
"""
Type 4 – Numeric quirks (single-input scalar chains)
Tests fusion behavior with extreme numeric values and various scalar magnitudes.

Supported ops: linear, relu, add (scalar), mul (scalar), flatten
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class T4Model1_SmallMagnitudeOps(nn.Module):
    """
    x -> *1e-3 -> +1e-3 -> ReLU
    Tests numerical behavior with tiny scalars.
    Expected: 1 fusion group with 3 ops
    Tests if tiny scalars are handled correctly in fusion
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * 1e-3
        h = h + 1e-3
        h = F.relu(h)
        return h


class T4Model2_LargeMagnitudeOps(nn.Module):
    """
    x -> *100.0 -> +50.0 -> ReLU
    Tests behavior with large-magnitude scalars.
    Expected: 1 fusion group with 3 ops
    Tests if large scalars are handled correctly in fusion
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * 100.0
        h = h + 50.0
        h = F.relu(h)
        return h


class T4Model3_ScalarOnlyLongChain(nn.Module):
    """
    x -> *0.5 -> *1.5 -> +0.4 -> +0.9 -> ReLU
    Pure scalar elementwise chain, no modules.
    Expected: 1 fusion group with 5 ops
    Tests fusion on pure elementwise operations without linear
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * 0.5
        h = h * 1.5
        h = h + 0.4
        h = h + 0.9
        h = F.relu(h)
        return h


class T4Model4_MixedMagnitudeChain(nn.Module):
    """
    x -> *2.0 -> +0.1 -> *2.0 -> ReLU
    Tests mixed magnitude scalar chain.
    Expected: 1 fusion group with 4 ops
    Tests fusion with repeated operation types
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * 2.0
        h = h + 0.1
        h = h * 2.0
        h = F.relu(h)
        return h


# Export list for this test category
T4_MODELS = [
    T4Model1_SmallMagnitudeOps,
    T4Model2_LargeMagnitudeOps,
    T4Model3_ScalarOnlyLongChain,
    T4Model4_MixedMagnitudeChain,
]