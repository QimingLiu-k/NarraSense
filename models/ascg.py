"""Adaptive Spatial-Channel Gate (ASCG).

Jointly models channel and spatial dependencies through a dual-branch
gating mechanism, as described in Section III-B3 of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASCG(nn.Module):
    """Adaptive Spatial-Channel Gate.

    ASCG(X) = sigmoid(FC2(FC1(GAP(X))) + FC3(X)) * X

    Args:
        channels (int): Number of input channels.
        reduction (int): Bottleneck reduction ratio for the channel branch.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 1)

        # Channel branch: GAP -> FC1 -> ReLU -> FC2
        self.fc1 = nn.Linear(channels, mid, bias=False)
        self.fc2 = nn.Linear(mid, channels, bias=False)

        # Spatial branch: pointwise projection
        self.fc3 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) feature tensor.

        Returns:
            Gated feature tensor of the same shape as x.
        """
        B, C, H, W = x.shape

        # Channel branch
        gap = x.mean(dim=[2, 3])               # (B, C)
        ch_gate = self.fc2(F.relu(self.fc1(gap)))  # (B, C)
        ch_gate = ch_gate.view(B, C, 1, 1)

        # Spatial branch
        sp_gate = self.fc3(x)                  # (B, C, H, W)

        gate = self.sigmoid(ch_gate + sp_gate)
        return gate * x
