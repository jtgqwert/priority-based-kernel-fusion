# models/base_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class LongChainMLP(nn.Module):
    """
    Simple benchmark model:
      x -> Linear -> [relu, *2, +1] repeated num_layers times
    So total elementwise chain length = 3 * num_layers.
    """
    def __init__(self, dim: int = 1024, num_layers: int = 10):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        for _ in range(self.num_layers):
            out = F.relu(out)
            out = out * 2
            out = out + 1
        return out

