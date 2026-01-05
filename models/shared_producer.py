import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedProducerDeepChain(nn.Module):
    """
    Simplified 'shared producer' benchmark that respects the single-input
    fusion restriction.

    Structure (single-input chain off a 'producer' Linear):

        h = Linear(x)          # producer (non-elementwise, not fused)
        y = h
        for i in range(depth):
            y = relu(y)
            y = a * y + c      # scalar a, c -> still single graph input

        y = sigmoid(y)

    - All fused nodes are elementwise and use exactly ONE tensor input
      (plus Python scalars), so any FusionGroup built from this chain
      will have len(fg.inputs) == 1.

    - This is a good test to compare GREEDY vs PRIORITY, because
      the cost model can decide whether very large fusion groups
      (long chains) are beneficial or should be split.
    """

    def __init__(
        self,
        d_model: int = 1024,
        depth: int = 8,
        scale: float = 1.1,
        bias: float = 0.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.depth = depth
        self.scale = float(scale)
        self.bias = float(bias)

        # Shared producer
        self.lin = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, d_model]
        """
        h = self.lin(x)  # [B, d_model]

        y = h
        for _ in range(self.depth):
            # All of these are elementwise with a SINGLE tensor input.
            y = F.relu(y)
            y = y * self.scale
            y = y + self.bias

        # One more non-linear at the end
        y = torch.sigmoid(y)
        return y
