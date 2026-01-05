# models/multiple_groups.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiBlockMLP(nn.Module):
    """
    x -> Linear1 -> [relu, *2, +1] repeated L times
      -> Linear2 -> [relu, *3, +2] repeated L times
      -> Linear3 -> [relu, *4, +3] repeated L times

    Each block has a long elementwise chain. Under the penalized
    cost model, priority-based fusion can split these chains into
    multiple smaller groups, while greedy fuses each block fully.
    """
    def __init__(self, dim: int = 1024, num_layers_per_block: int = 6):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.linear3 = nn.Linear(dim, dim)
        self.L = num_layers_per_block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        h = self.linear1(x)
        for _ in range(self.L):
            h = F.relu(h)
            h = h * 2
            h = h + 1

        # Block 2
        h = self.linear2(h)
        for _ in range(self.L):
            h = F.relu(h)
            h = h * 3
            h = h + 2

        # Block 3
        h = self.linear3(h)
        for _ in range(self.L):
            h = F.relu(h)
            h = h * 4
            h = h + 3

        return h