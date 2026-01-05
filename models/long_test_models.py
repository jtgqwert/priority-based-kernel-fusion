import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Long / heavy models for benchmarking
# ============================================================


class LongModel1_DeepMLP256x6(nn.Module):
    """
    Input: [B, 256]
    6 layers of 256-dim MLP with scalar eltwise chains between linears.
    Good deep baseline.
    """
    feature_dim = 256

    def __init__(self):
        super().__init__()
        dim = self.feature_dim
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.fc3 = nn.Linear(dim, dim)
        self.fc4 = nn.Linear(dim, dim)
        self.fc5 = nn.Linear(dim, dim)
        self.fc6 = nn.Linear(dim, dim)

    def _block(self, h: torch.Tensor) -> torch.Tensor:
        h = F.relu(h)
        h = h * 1.1
        h = h + 0.2
        h = h * 0.9
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self._block(h)
        h = self.fc2(h)
        h = self._block(h)
        h = self.fc3(h)
        h = self._block(h)
        h = self.fc4(h)
        h = self._block(h)
        h = self.fc5(h)
        h = self._block(h)
        h = self.fc6(h)
        h = self._block(h)
        return h


class LongModel2_DeepMLP512x6(nn.Module):
    """
    Input: [B, 512]
    Wider 512-dim MLP, 6 layers, more FLOPs per layer.
    """
    feature_dim = 512

    def __init__(self):
        super().__init__()
        dim = self.feature_dim
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.fc3 = nn.Linear(dim, dim)
        self.fc4 = nn.Linear(dim, dim)
        self.fc5 = nn.Linear(dim, dim)
        self.fc6 = nn.Linear(dim, dim)

    def _block(self, h: torch.Tensor) -> torch.Tensor:
        h = h * 1.05
        h = h + 0.1
        h = F.relu(h)
        h = h * 0.95
        h = h + 0.05
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self._block(h)
        h = self.fc2(h)
        h = self._block(h)
        h = self.fc3(h)
        h = self._block(h)
        h = self.fc4(h)
        h = self._block(h)
        h = self.fc5(h)
        h = self._block(h)
        h = self.fc6(h)
        h = self._block(h)
        return h


class LongModel3_DeepMLP1024x4(nn.Module):
    """
    Input: [B, 1024]
    Very wide MLP (1024 dims) with 4 layers and long scalar chains.
    """
    feature_dim = 1024

    def __init__(self):
        super().__init__()
        dim = self.feature_dim
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.fc3 = nn.Linear(dim, dim)
        self.fc4 = nn.Linear(dim, dim)

    def _heavy_chain(self, h: torch.Tensor) -> torch.Tensor:
        # Long chain of scalar ops + ReLUs
        h = h + 0.1
        h = h * 1.1
        h = F.relu(h)
        h = h + (-0.2)
        h = h * 0.95
        h = F.relu(h)
        h = h + 0.3
        h = h * 1.05
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self._heavy_chain(h)
        h = self.fc2(h)
        h = self._heavy_chain(h)
        h = self.fc3(h)
        h = self._heavy_chain(h)
        h = self.fc4(h)
        h = self._heavy_chain(h)
        return h


class LongModel4_StaggeredDims_256_512_256(nn.Module):
    """
    Input: [B, 256]
    256 -> 512 -> 512 -> 256 with scalar chains between.
    Tests non-constant hidden dims.
    """
    feature_dim = 256

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(256, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)

    def _eltwise(self, h: torch.Tensor) -> torch.Tensor:
        h = F.relu(h)
        h = h * 1.2
        h = h + (-0.4)
        h = h * 0.8
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self._eltwise(h)
        h = self.fc2(h)
        h = self._eltwise(h)
        h = self.fc3(h)
        h = self._eltwise(h)
        return h


class LongModel5_DeepScalarChainOnly(nn.Module):
    """
    Input: [B, 512]
    No linears at all – just a very long scalar elementwise chain.
    Pure stress test for your fuser.
    """
    feature_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        # Repeat a pattern many times
        for _ in range(8):
            h = h * 1.01
            h = h + 0.1
            h = F.relu(h)
            h = h * 0.99
            h = h + (-0.05)
            h = F.relu(h)
        return h


class LongModel6_DeepBlocks_256x8(nn.Module):
    """
    Input: [B, 256]
    8 blocky layers, each Linear + moderate scalar chain.
    """
    feature_dim = 256

    def __init__(self):
        super().__init__()
        dim = self.feature_dim
        self.fcs = nn.ModuleList([nn.Linear(dim, dim) for _ in range(8)])

    def _block(self, h: torch.Tensor) -> torch.Tensor:
        h = F.relu(h)
        h = h * 1.02
        h = h + 0.02
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for fc in self.fcs:
            h = fc(h)
            h = self._block(h)
        return h


class LongModel7_DeepNarrow128x10(nn.Module):
    """
    Input: [B, 128]
    Narrow but *very* deep: 10 Linear layers, small dim.
    """
    feature_dim = 128

    def __init__(self):
        super().__init__()
        dim = self.feature_dim
        self.fcs = nn.ModuleList([nn.Linear(dim, dim) for _ in range(10)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, fc in enumerate(self.fcs):
            h = fc(h)
            # vary scalars slightly by layer index (but inline literals to avoid getattr)
            h = h * (1.0 + 0.01 * (i + 1))
            h = h + (0.01 * (i - 5))
            h = F.relu(h)
        return h


class LongModel8_WideTail512to2048(nn.Module):
    """
    Input: [B, 512]
    Grows to 2048-dim and stays wide, heavy at the tail.
    """
    feature_dim = 512

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(512, 1024)
        self.fc2 = nn.Linear(1024, 2048)
        self.fc3 = nn.Linear(2048, 2048)

    def _post_chain(self, h: torch.Tensor) -> torch.Tensor:
        h = h * 1.1
        h = h + (-0.1)
        h = F.relu(h)
        h = h * 0.9
        h = h + 0.2
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = F.relu(h)
        h = self.fc2(h)
        h = self._post_chain(h)
        h = self.fc3(h)
        h = self._post_chain(h)
        return h


class LongModel9_HeavyHeadChain(nn.Module):
    """
    Input: [B, 256]
    Moderate MLP body, then a *very* long scalar chain at the head.
    """
    feature_dim = 256

    def __init__(self):
        super().__init__()
        dim = self.feature_dim
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.fc3 = nn.Linear(dim, dim)

    def _very_long_chain(self, h: torch.Tensor) -> torch.Tensor:
        # repeat scalar chain
        for _ in range(6):
            h = h + 0.05
            h = h * 1.05
            h = F.relu(h)
            h = h + (-0.1)
            h = h * 0.95
            h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = F.relu(h)
        h = self.fc2(h)
        h = F.relu(h)
        h = self.fc3(h)
        h = self._very_long_chain(h)
        return h


class LongModel10_MixDepthWidth(nn.Module):
    """
    Input: [B, 384]
    384 -> 384 -> 768 -> 768 -> 384 with scalar chains between.
    Mixes depth + width changes.
    """
    feature_dim = 384

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(384, 384)
        self.fc2 = nn.Linear(384, 768)
        self.fc3 = nn.Linear(768, 768)
        self.fc4 = nn.Linear(768, 384)

    def _chain(self, h: torch.Tensor) -> torch.Tensor:
        h = h * 1.03
        h = h + (-0.15)
        h = F.relu(h)
        h = h * 0.97
        h = h + 0.05
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self._chain(h)
        h = self.fc2(h)
        h = self._chain(h)
        h = self.fc3(h)
        h = self._chain(h)
        h = self.fc4(h)
        h = self._chain(h)
        return h


LONG_FUSION_TEST_MODELS = [
    LongModel1_DeepMLP256x6,
    LongModel2_DeepMLP512x6,
    LongModel3_DeepMLP1024x4,
    LongModel4_StaggeredDims_256_512_256,
    LongModel5_DeepScalarChainOnly,
    LongModel6_DeepBlocks_256x8,
    LongModel7_DeepNarrow128x10,
    LongModel8_WideTail512to2048,
    LongModel9_HeavyHeadChain,
    LongModel10_MixDepthWidth,
]

