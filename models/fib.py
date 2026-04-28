"""Frequency-aware Interaction Block (FIB).

Decomposes feature maps with DWT, recalibrates via ASCG, then uses
cross-attention to interact with detection queries.
See Section III-B1 of the paper.
"""

import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward

from .ascg import ASCG


class FIB(nn.Module):
    """Frequency-aware Interaction Block.

    FIB(F_i, Q) = CrossAttn(Q, Reshape(ASCG(F_h) * ASCG(F_l)))

    Args:
        feature_dim (int): Channel dimension of input feature maps.
        query_dim (int): Dimension of detection queries (D).
        num_heads (int): Number of attention heads for cross-attention.
        wavelet (str): Wavelet type (default: 'haar').
    """

    def __init__(
        self,
        feature_dim: int,
        query_dim: int,
        num_heads: int = 8,
        wavelet: str = "haar",
    ):
        super().__init__()
        self.dwt = DWTForward(J=1, wave=wavelet, mode="zero")

        # ASCG for high- and low-frequency sub-bands
        self.ascg_h = ASCG(feature_dim * 3)  # 3 high-freq sub-bands (LH, HL, HH)
        self.ascg_l = ASCG(feature_dim)      # 1 low-freq sub-band (LL)

        # Project fused frequency features to query_dim for cross-attention
        self.proj = nn.Linear(feature_dim * 4, query_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(query_dim)

    def forward(self, feature: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature: (B, C, H, W) feature map F_i.
            queries: (B, N, D) detection queries Q_in.

        Returns:
            Updated queries (B, N, D).
        """
        B, C, H, W = feature.shape

        # DWT decomposition: Yl (LL), Yh (list of [LH, HL, HH])
        Yl, Yh = self.dwt(feature)   # Yl: (B, C, H/2, W/2), Yh[0]: (B, C, 3, H/2, W/2)

        # Reshape high-freq: (B, 3C, H/2, W/2)
        F_h = Yh[0].flatten(1, 2)
        F_l = Yl

        F_h_gated = self.ascg_h(F_h)  # (B, 3C, H/2, W/2)
        F_l_gated = self.ascg_l(F_l)  # (B, C, H/2, W/2)

        # Fuse: element-wise product across spatial positions
        # Align channels by concatenation then project
        Fh2 = F_h_gated.flatten(2).permute(0, 2, 1)  # (B, HW/4, 3C)
        Fl2 = F_l_gated.flatten(2).permute(0, 2, 1)  # (B, HW/4, C)
        fused = torch.cat([Fh2, Fl2], dim=-1)         # (B, HW/4, 4C)
        kv = self.proj(fused)                          # (B, HW/4, D)

        out, _ = self.cross_attn(queries, kv, kv)
        return self.norm(out + queries)
