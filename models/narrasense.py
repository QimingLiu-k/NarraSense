"""NarraSense: main model integrating all four stages.

Stage 1: Multi-scale feature extraction (Backbone + FPN)
Stage 2: Narrative-enhanced detection (FIB + QCE + ASCG)
Stage 3: Motion Mamba Tracking (MM-Tracker)
Stage 4: Entangled-clue scene segmentation + narrative centrality
"""

import torch
import torch.nn as nn

from .backbone import build_backbone
from .narrative_detection import MultiScaleNarrativeDetector
from .mm_tracker import MotionMambaTracker
from .entangled_clue import EntangledClueDetector
from .centrality import NarrativeCentralityModule


class NarraSense(nn.Module):
    """End-to-end character-centric film understanding framework.

    Args:
        backbone_name (str): Backbone identifier ('swin_t', 'resnet50', 'resnet101').
        pretrained (bool): Use ImageNet pre-trained backbone weights.
        num_queries (int): Number of learnable detection queries N.
        hidden_dim (int): Shared hidden/query dimension D.
        num_prototypes (int): QCE prototype count M.
        search_radius (int): MM-Tracker correlation search radius r.
        num_gcn_layers (int): Entangled-clue GCN depth.
        centrality_hidden (int): Narrative centrality MLP hidden size.
        num_classes (int): Detection classes (1 = character).
    """

    def __init__(
        self,
        backbone_name: str = "swin_t",
        pretrained: bool = True,
        num_queries: int = 300,
        hidden_dim: int = 256,
        num_prototypes: int = 64,
        search_radius: int = 4,
        num_gcn_layers: int = 2,
        centrality_hidden: int = 32,
        num_classes: int = 1,
    ):
        super().__init__()

        # Stage 1 — Feature extraction
        self.backbone, self.fpn, fpn_out = build_backbone(
            backbone_name, pretrained, hidden_dim
        )

        # Stage 2 — Narrative-aware detection
        # FPN produces 3 scales (stride 8, 16, 32)
        self.detector = MultiScaleNarrativeDetector(
            feature_dims=[fpn_out] * 3,
            query_dim=hidden_dim,
            num_classes=num_classes,
            num_queries=num_queries,
            num_prototypes=num_prototypes,
        )

        # Stage 3 — Motion Mamba Tracker
        self.tracker = MotionMambaTracker(
            feature_dim=fpn_out,
            search_radius=search_radius,
        )

        # Stage 4a — Scene boundary detection
        self.scene_detector = EntangledClueDetector(
            visual_dim=hidden_dim,
            embed_dim=hidden_dim,
            gcn_hidden=hidden_dim,
            num_gcn_layers=num_gcn_layers,
        )

        # Stage 4b — Narrative centrality
        self.centrality = NarrativeCentralityModule(centrality_hidden)

        # Transformer encoder for Stage 2 initialization (finest scale)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=8, batch_first=True, dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def extract_features(self, frames: torch.Tensor):
        """Extract multi-scale FPN features.

        Args:
            frames: (B, 3, H, W) input frames.

        Returns:
            List of 3 FPN feature maps [P3, P4, P5].
        """
        c_feats = self.backbone(frames)   # [C3, C4, C5]
        p_feats = self.fpn(c_feats)       # [P3, P4, P5]
        return p_feats

    def forward(
        self,
        frames_t: torch.Tensor,
        frames_t1: torch.Tensor = None,
        shot_self_clues: torch.Tensor = None,
        shot_ent_clues: torch.Tensor = None,
        centrality_features: torch.Tensor = None,
    ):
        """Full forward pass.

        Args:
            frames_t:  (B, 3, H, W) frames at time t.
            frames_t1: (B, 3, H, W) frames at time t+1 (required for tracking).
            shot_self_clues:  (S, D) visual self-clues for S shots.
            shot_ent_clues:   (S, D) entangled-clues for S shots.
            centrality_features: (num_chars, 4) pre-computed [TF, SP, CC, SD].

        Returns:
            dict with keys:
              'cls_logits'    — list of per-scale class logits
              'boxes'         — list of per-scale box predictions
              'embeddings'    — identity embeddings (B, N, D)
              'motion_map'    — (B, 2, H, W) displacement map (if frames_t1 given)
              'boundary_logits'— (S-1,) scene boundary scores (if shot clues given)
              'centrality'    — (num_chars,) NC scores (if features given)
        """
        B = frames_t.shape[0]
        out = {}

        # Stage 1
        p_feats = self.extract_features(frames_t)  # [P3, P4, P5]

        # Stage 2: encode finest scale first
        p3_flat = p_feats[0].flatten(2).permute(0, 2, 1)          # (B, HW, D)
        p3_enc = self.transformer_encoder(p3_flat)
        p3_enc = p3_enc.permute(0, 2, 1).reshape_as(p_feats[0])

        # Multi-scale narrative detection (use P3_enc, P4, P5)
        det_feats = [p3_enc] + p_feats[1:]
        cls_logits, boxes, embeddings, queries = self.detector(det_feats, B)
        out["cls_logits"] = cls_logits
        out["boxes"] = boxes
        out["embeddings"] = embeddings

        # Stage 3: tracking between consecutive frames
        if frames_t1 is not None:
            p_feats_t1 = self.extract_features(frames_t1)
            motion_map = self.tracker(p_feats[1], p_feats_t1[1])   # use stride-16 map
            out["motion_map"] = motion_map

        # Stage 4a: scene boundary
        if shot_self_clues is not None and shot_ent_clues is not None:
            boundary_logits = self.scene_detector(shot_self_clues, shot_ent_clues)
            out["boundary_logits"] = boundary_logits

        # Stage 4b: narrative centrality
        if centrality_features is not None:
            nc_scores = self.centrality(centrality_features)
            out["centrality"] = nc_scores

        return out


def build_narrasense(cfg: dict) -> NarraSense:
    """Build NarraSense from a config dict."""
    m = cfg.get("model", {})
    return NarraSense(
        backbone_name=m.get("backbone", "swin_t"),
        pretrained=m.get("pretrained", True),
        num_queries=m.get("num_queries", 300),
        hidden_dim=m.get("hidden_dim", 256),
        num_prototypes=m.get("num_prototypes", 64),
        search_radius=m.get("mamba_search_radius", 4),
        num_gcn_layers=m.get("num_gcn_layers", 2),
        centrality_hidden=m.get("centrality_mlp_hidden", 32),
    )
