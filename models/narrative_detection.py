"""Narrative-Aware Detection Module.

Combines FIB and QCE with self-attention to progressively enrich
detection queries across multi-scale feature maps.
See Section III-B of the paper.
"""

import torch
import torch.nn as nn

from .fib import FIB
from .qce import QCE


class NarrativeAwareDetectionModule(nn.Module):
    """Narrative-Aware Detection Module (one scale).

    Q_out = SA(FIB(F_i, Q_in) + QCE(F_i, Q_in)) + Q_in

    Args:
        feature_dim (int): Feature map channel dimension C.
        query_dim (int): Query dimension D.
        num_heads (int): Attention heads for self-attention and FIB cross-attention.
        num_prototypes (int): Number of QCE prototypes M.
        wavelet (str): DWT wavelet type.
        dropout (float): Dropout probability.
    """

    def __init__(
        self,
        feature_dim: int,
        query_dim: int,
        num_heads: int = 8,
        num_prototypes: int = 64,
        wavelet: str = "haar",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fib = FIB(feature_dim, query_dim, num_heads, wavelet)
        self.qce = QCE(feature_dim, num_prototypes)

        # Project QCE output (spatial feature) to query space
        self.qce_proj = nn.Linear(feature_dim, query_dim)

        # Self-attention over combined features
        self.self_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(query_dim)
        self.norm2 = nn.LayerNorm(query_dim)

        self.ffn = nn.Sequential(
            nn.Linear(query_dim, query_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim * 4, query_dim),
        )

    def forward(self, feature: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature: (B, C, H, W) feature map at scale i.
            queries: (B, N, D) input queries.

        Returns:
            Enriched queries (B, N, D).
        """
        B, C, H, W = feature.shape

        # FIB output: (B, N, D)
        fib_out = self.fib(feature, queries)

        # QCE output: (B, C, H, W) -> average-pool to query-compatible tokens
        qce_feat = self.qce(feature, queries)              # (B, C, H, W)
        qce_tokens = qce_feat.flatten(2).permute(0, 2, 1) # (B, HW, C)
        qce_tokens = self.qce_proj(qce_tokens)             # (B, HW, D)

        # Combine FIB and QCE: cross-scale enrichment
        combined = fib_out + queries

        # Self-attention
        sa_out, _ = self.self_attn(combined, combined, combined)
        combined = self.norm1(sa_out + combined)

        # FFN
        out = self.norm2(self.ffn(combined) + combined)

        return out


class MultiScaleNarrativeDetector(nn.Module):
    """Multi-scale Narrative-Aware Detection with scale-specific heads.

    Applies the NarrativeAwareDetectionModule at each FPN scale
    and produces detection predictions (boxes + embeddings).

    Args:
        feature_dims (list[int]): Channel dims per scale, e.g. [256, 256, 256].
        query_dim (int): Query dimension D.
        num_classes (int): Number of detection classes (typically 1 for character).
        num_queries (int): Number of learnable queries N.
        num_heads (int): Attention heads.
        num_prototypes (int): QCE prototypes.
    """

    def __init__(
        self,
        feature_dims: list,
        query_dim: int = 256,
        num_classes: int = 1,
        num_queries: int = 300,
        num_heads: int = 8,
        num_prototypes: int = 64,
    ):
        super().__init__()
        self.num_scales = len(feature_dims)

        self.modules_list = nn.ModuleList([
            NarrativeAwareDetectionModule(
                feature_dim=dim,
                query_dim=query_dim,
                num_heads=num_heads,
                num_prototypes=num_prototypes,
            )
            for dim in feature_dims
        ])

        # Per-scale detection heads
        self.cls_heads = nn.ModuleList([
            nn.Linear(query_dim, num_classes) for _ in feature_dims
        ])
        self.box_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(query_dim, query_dim),
                nn.ReLU(),
                nn.Linear(query_dim, 4),
                nn.Sigmoid(),
            )
            for _ in feature_dims
        ])
        # Identity embedding head (for re-ID)
        self.embed_head = nn.Linear(query_dim, query_dim)

        # Learnable initial queries
        self.query_embed = nn.Embedding(num_queries, query_dim)

    def forward(self, features: list, batch_size: int):
        """
        Args:
            features: list of (B, C_i, H_i, W_i) feature maps from FPN,
                      starting from the finest scale (stride 8) to coarser.
            batch_size (int): Batch size B.

        Returns:
            all_cls (list): Per-scale class logits, each (B, N, num_classes).
            all_boxes (list): Per-scale boxes (B, N, 4) in [cx, cy, w, h] normalized.
            embeddings (torch.Tensor): Identity embeddings (B, N, D).
            queries (torch.Tensor): Final enriched queries (B, N, D).
        """
        queries = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)

        all_cls, all_boxes = [], []
        for i, (feat, module, cls_head, box_head) in enumerate(
            zip(features, self.modules_list, self.cls_heads, self.box_heads)
        ):
            queries = module(feat, queries)
            all_cls.append(cls_head(queries))
            all_boxes.append(box_head(queries))

        embeddings = self.embed_head(queries)
        return all_cls, all_boxes, embeddings, queries
