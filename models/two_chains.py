# models/multi_segment_chain.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiSegmentChain(nn.Module):
    """
    Benchmark with THREE deep elementwise segments separated by Linear layers.

    Structure:

        # Segment 1
        y = lin0(x)
        repeat depth1 times:
            y = relu(y)
            y = y * scale1
            y = y + bias1

        # Segment 2
        y = lin1(y)
        repeat depth2 times:
            y = relu(y)
            y = y * scale2
            y = y + bias2

        # Segment 3
        y = lin2(y)
        repeat depth3 times:
            y = relu(y)
            y = y * scale3
            y = y + bias3

        y = sigmoid(y)
        return y

    Notes:
    - Single input tensor x, single output tensor y.
    - All fused ops (relu, mul by scalar, add scalar, sigmoid) have ONE tensor
      input, so any FusionGroup built from them has len(fg.inputs) == 1.
    - The three Linear layers act as fusion barriers, creating three separate
      fusion regions. Greedy tends to fuse each region into a single large
      group; priority can split them when gamma / k_cap penalize large groups.
    """

    def __init__(
        self,
        d_model: int = 1024,
        depth1: int = 4,
        depth2: int = 8,
        depth3: int = 12,
        scale1: float = 1.05,
        bias1: float = 0.1,
        scale2: float = 1.10,
        bias2: float = 0.2,
        scale3: float = 1.15,
        bias3: float = 0.3,
    ):
        super().__init__()
        self.d_model = d_model

        # Per-segment depths
        self.depth1 = depth1
        self.depth2 = depth2
        self.depth3 = depth3

        # Producers / barriers
        self.lin0 = nn.Linear(d_model, d_model, bias=True)
        self.lin1 = nn.Linear(d_model, d_model, bias=True)
        self.lin2 = nn.Linear(d_model, d_model, bias=True)

        # Store scalar params as floats so they appear as constants in the graph
        self.scale1 = float(scale1)
        self.bias1 = float(bias1)
        self.scale2 = float(scale2)
        self.bias2 = float(bias2)
        self.scale3 = float(scale3)
        self.bias3 = float(bias3)

    def _segment(self, y: torch.Tensor, depth: int, scale: float, bias: float):
        """
        Apply a chain of elementwise ops:
            for _ in range(depth):
                y = relu(y)
                y = y * scale
                y = y + bias
        """
        for _ in range(depth):
            y = F.relu(y)
            y = y * scale
            y = y + bias
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, d_model]
        Returns: [B, d_model]
        """
        # Segment 1
        y = self.lin0(x)
        y = self._segment(y, self.depth1, self.scale1, self.bias1)

        # Segment 2
        y = self.lin1(y)
        y = self._segment(y, self.depth2, self.scale2, self.bias2)

        # Segment 3
        y = self.lin2(y)
        y = self._segment(y, self.depth3, self.scale3, self.bias3)

        # Final nonlinearity
        y = torch.sigmoid(y)
        return y
