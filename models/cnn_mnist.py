import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibratedConvBlock(nn.Module):
    """
    Conv2d -> ReLU -> a * h + c

    - Conv2d: stays unfused (non-elementwise)
    - ReLU / mul / add: perfect single-input elementwise chain for our fuser.
    - a, c are Python floats so FX sees them as literal scalars.
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        a: float = 1.0,
        c: float = 0.0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True,
        )
        self.a = a  # scalar scale (Python float)
        self.c = c  # scalar bias (Python float)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = F.relu(h)     # -> call_function relu
        h = h * self.a    # -> call_function mul(scalar)
        h = h + self.c    # -> call_function add(scalar)
        return h


class MNISTFusedCNN(nn.Module):
    """
    A small but functional CNN for MNIST (28x28 grayscale):

      Input: [B, 1, 28, 28]

      Stage 1:
        ConvBlock(1 -> 32)  -> 28x28
        MaxPool 2x2         -> 14x14

      Stage 2:
        ConvBlock(32 -> 64) -> 14x14
        MaxPool 2x2         -> 7x7

      Head:
        Flatten -> Linear(64*7*7 -> 128) -> ReLU -> Linear(128 -> 10)

    The two ConvBlocks each create a fuseable chain:
      relu -> mul(scalar) -> add(scalar)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()

        # Two conv stages
        self.block1 = CalibratedConvBlock(1, 32, kernel_size=3, stride=1, padding=1)
        self.block2 = CalibratedConvBlock(32, 64, kernel_size=3, stride=1, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        # After two 2x2 pools: 28 -> 14 -> 7, channels = 64
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, 28, 28]
        h = self.block1(x)    # [B, 32, 28, 28]
        h = self.pool(h)      # [B, 32, 14, 14]

        h = self.block2(h)    # [B, 64, 14, 14]
        h = self.pool(h)      # [B, 64, 7, 7]

        h = torch.flatten(h, 1)  # [B, 64*7*7]
        h = F.relu(self.fc1(h))
        logits = self.fc2(h)     # [B, 10]
        return logits
