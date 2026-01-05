# models/base_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ToyMLP(nn.Module):
    def __init__(self, dim: int = 1024):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        out = F.relu(out) # we use functional relu so it appears as call_function in FX
        out = out * 2
        out = out + 1
        return out


def get_example_inputs(batch: int = 32, dim: int = 1024, device: str = "cuda"):
    x = torch.randn(batch, dim, device=device, dtype=torch.float32)
    return (x,)
