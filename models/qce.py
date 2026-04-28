"""Query-driven Context Extractor (QCE).

Provides contextual enhancement through a Prototype Learning Unit (PLU).
See Section III-B2 of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ascg import ASCG


class QCE(nn.Module):
    """Query-driven Context Extractor.

    A = Softmax(Conv1x1(F_i).reshape)          shape: (HW, M)
    P = A^T * F_flat                            shape: (M, D)
    QCE(F_i, Q) = ASCG(Reshape(A * P))

    Args:
        feature_dim (int): Channel dimension C of feature map F_i.
        num_prototypes (int): Number of prototypes M.
    """

    def __init__(self, feature_dim: int, num_prototypes: int = 64):
        super().__init__()
        self.M = num_prototypes

        # Soft assignment logits
        self.assign_conv = nn.Conv2d(feature_dim, num_prototypes, kernel_size=1)

        # Gate output before returning
        self.ascg = ASCG(feature_dim)

        # Project prototype-reconstructed features back to feature_dim if needed
        self.out_proj = nn.Conv2d(feature_dim, feature_dim, kernel_size=1)

    def forward(self, feature: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature: (B, C, H, W) feature map F_i.
            queries: (B, N, D) detection queries (unused in forward, kept for
                     interface consistency with FIB).

        Returns:
            Context-enhanced feature (B, C, H, W) after ASCG gating.
        """
        B, C, H, W = feature.shape

        # Soft assignment: (B, M, H, W) -> (B, HW, M)
        logits = self.assign_conv(feature)                     # (B, M, H, W)
        A = F.softmax(logits.flatten(2).permute(0, 2, 1), dim=-1)  # (B, HW, M)

        # Feature flatten: (B, HW, C)
        F_flat = feature.flatten(2).permute(0, 2, 1)

        # Prototypes: (B, M, C)
        P = torch.bmm(A.permute(0, 2, 1), F_flat)

        # Reconstruct: (B, HW, C) -> (B, C, H, W)
        F_ctx = torch.bmm(A, P)                                # (B, HW, C)
        F_ctx = F_ctx.permute(0, 2, 1).reshape(B, C, H, W)

        # Project and gate
        F_ctx = self.out_proj(F_ctx)
        return self.ascg(F_ctx)
