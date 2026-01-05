import torch
import torch.nn as nn
import torch.nn.functional as F


class LongWeirdElementwiseMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 4096,
        depth1: int = 8,
        depth2: int = 8,
        num_classes: int = 10,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

        self.depth1 = depth1
        self.depth2 = depth2

    def _tower_block_1(self, h: torch.Tensor) -> torch.Tensor:
        # 7 elementwise ops in a fixed pattern, single tensor input.
        h = F.relu(h)
        h = h * 1.1       # mul(scalar)
        h = h + 0.1       # add(scalar)
        h = torch.tanh(h)
        h = h * 0.9       # mul(scalar)
        h = h + 0.05      # add(scalar)
        h = torch.sigmoid(h)
        return h

    def _tower_block_2(self, h: torch.Tensor) -> torch.Tensor:
        # Slightly different pattern, still single-input elementwise.
        h = torch.tanh(h)
        h = h * 0.7
        h = h + 0.2
        h = F.relu(h)
        h = h * 1.3
        h = h + 0.15
        h = torch.sigmoid(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, input_dim]
        h = self.fc1(x)   # [B, H]  -- non-elementwise (barrier for fusion)

        # Tower 1: long single-input chain on [B, H]
        for _ in range(self.depth1):
            h = self._tower_block_1(h)

        # Another non-elementwise barrier
        h = self.fc_mid(h)  # [B, H]

        # Tower 2: another long single-input chain on [B, H]
        for _ in range(self.depth2):
            h = self._tower_block_2(h)

        logits = self.fc_out(h)  # [B, num_classes]
        return logits


class VeryLongElementwiseMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 4096,
        depth1: int = 24,   # was 8
        depth2: int = 24,   # was 8
        num_classes: int = 10,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

        self.depth1 = depth1
        self.depth2 = depth2

    def _tower_block_1(self, h: torch.Tensor) -> torch.Tensor:
        # 7 elementwise ops
        h = F.relu(h)
        h = h * 1.1
        h = h + 0.1
        h = torch.tanh(h)
        h = h * 0.9
        h = h + 0.05
        h = torch.sigmoid(h)
        return h

    def _tower_block_2(self, h: torch.Tensor) -> torch.Tensor:
        # Another 7 elementwise ops
        h = torch.tanh(h)
        h = h * 0.7
        h = h + 0.2
        h = F.relu(h)
        h = h * 1.3
        h = h + 0.15
        h = torch.sigmoid(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)

        for _ in range(self.depth1):
            h = self._tower_block_1(h)   # ≈ 7 * 24 = 168 ops

        h = self.fc_mid(h)

        for _ in range(self.depth2):
            h = self._tower_block_2(h)   # another 168 ops

        logits = self.fc_out(h)
        return logits
