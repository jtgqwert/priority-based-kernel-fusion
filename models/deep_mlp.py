# models/mlp_elementwise.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepElementwiseMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 4096,
        depth: int = 12,
        num_classes: int = 10,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.depth = depth

        # Use Python floats instead of Parameters so FX sees scalars, not nodes.
        self.a = [1.0 for _ in range(depth)]
        self.c = [0.0 for _ in range(depth)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)   # [B, H]

        for i in range(self.depth):
            h = F.relu(h)
            h = h * self.a[i]    # scalar literal
            h = h + self.c[i]    # scalar literal
            h = torch.tanh(h)

        logits = self.fc2(h)
        return logits
