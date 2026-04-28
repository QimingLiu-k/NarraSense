"""Entangled-Clue Scene Boundary Detection.

Encodes character co-occurrence relationships via a GCN to construct
entangled-clue shot representations, enabling robust scene boundary
detection beyond visual similarity.
See Section III-D of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
except ImportError:
    GCNConv = None


class CharacterCoOccurrenceGCN(nn.Module):
    """GCN operating on a character co-occurrence graph within a shot.

    Nodes  : detected characters (represented by identity embeddings + box features).
    Edges  : co-occurrence within the same shot (weighted by co-occurrence count).
    Output : shot-level entangled-clue embedding phi_ent.

    Args:
        node_dim (int): Input node feature dimension (embedding dim + 4 for box).
        hidden_dim (int): GCN hidden dimension.
        out_dim (int): Output shot embedding dimension.
        num_layers (int): Number of GCN layers.
    """

    def __init__(
        self,
        node_dim: int = 260,  # 256 embedding + 4 box coords
        hidden_dim: int = 256,
        out_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        if GCNConv is None:
            raise ImportError(
                "torch_geometric is not installed. "
                "Run: pip install torch_geometric"
            )
        self.convs = nn.ModuleList()
        dims = [node_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.convs.append(GCNConv(dims[i], dims[i + 1]))

        self.norms = nn.ModuleList([
            nn.LayerNorm(dims[i + 1]) for i in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (num_nodes, node_dim) node features.
            edge_index: (2, num_edges) COO edge indices.
            edge_weight: (num_edges,) edge weights (co-occurrence counts).

        Returns:
            Shot-level embedding (out_dim,) via mean pooling over nodes.
        """
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x, edge_index, edge_weight)))
        return x.mean(dim=0)  # Global mean pooling -> shot embedding


class EntangledClueDetector(nn.Module):
    """Entangled-Clue Scene Boundary Detector.

    For each shot s_t, constructs:
      - self-clue  phi_self(s_t): average-pooled visual features
      - entangled-clue phi_ent(s_t): GCN over character co-occurrence graph

    Scene boundary score:
      SB(s_t, s_{t+1}) = 1 - alpha_s * cos(phi_self_t, phi_self_{t+1})
                           - (1-alpha_s) * cos(phi_ent_t, phi_ent_{t+1})

    Args:
        visual_dim (int): Dimension of visual (self-clue) features.
        embed_dim (int): Character identity embedding dimension.
        gcn_hidden (int): GCN hidden dimension.
        num_gcn_layers (int): Number of GCN layers.
    """

    def __init__(
        self,
        visual_dim: int = 256,
        embed_dim: int = 256,
        gcn_hidden: int = 256,
        num_gcn_layers: int = 2,
    ):
        super().__init__()
        node_dim = embed_dim + 4  # embedding + normalized [cx, cy, w, h]

        self.gcn = CharacterCoOccurrenceGCN(
            node_dim=node_dim,
            hidden_dim=gcn_hidden,
            out_dim=visual_dim,
            num_layers=num_gcn_layers,
        )

        # Learnable weighting between self-clue and entangled-clue
        self.alpha_s = nn.Parameter(torch.tensor(0.5))

        # Boundary classifier head
        self.boundary_head = nn.Sequential(
            nn.Linear(visual_dim * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def compute_self_clue(self, frame_features: torch.Tensor) -> torch.Tensor:
        """Average-pool frame features within a shot.

        Args:
            frame_features: (T_shot, C, H, W) features for frames in a shot.

        Returns:
            Self-clue vector (C,).
        """
        return frame_features.mean(dim=[0, 2, 3])  # (C,)

    def compute_entangled_clue(
        self,
        embeddings: torch.Tensor,
        boxes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute entangled-clue via GCN.

        Args:
            embeddings: (num_chars, D) identity embeddings in this shot.
            boxes: (num_chars, 4) normalized bounding boxes.
            edge_index: (2, E) co-occurrence edges.
            edge_weight: (E,) co-occurrence weights.

        Returns:
            Entangled-clue vector (D,).
        """
        node_feats = torch.cat([embeddings, boxes], dim=-1)  # (N, D+4)
        return self.gcn(node_feats, edge_index, edge_weight)

    def boundary_score(
        self,
        phi_self_t: torch.Tensor,
        phi_self_t1: torch.Tensor,
        phi_ent_t: torch.Tensor,
        phi_ent_t1: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scalar scene boundary score.

        SB = 1 - alpha_s * cos(self_t, self_{t+1})
               - (1-alpha_s) * cos(ent_t, ent_{t+1})

        Returns:
            Scalar boundary score in [0, 1] (higher = more likely boundary).
        """
        alpha = torch.sigmoid(self.alpha_s)
        sim_self = F.cosine_similarity(phi_self_t.unsqueeze(0), phi_self_t1.unsqueeze(0))
        sim_ent = F.cosine_similarity(phi_ent_t.unsqueeze(0), phi_ent_t1.unsqueeze(0))
        return 1.0 - alpha * sim_self - (1.0 - alpha) * sim_ent

    def forward(
        self,
        shot_self_clues: torch.Tensor,
        shot_ent_clues: torch.Tensor,
    ) -> torch.Tensor:
        """Predict boundary probabilities for a sequence of shots.

        Args:
            shot_self_clues: (S, D) self-clue embeddings for S shots.
            shot_ent_clues:  (S, D) entangled-clue embeddings for S shots.

        Returns:
            Boundary logits (S-1,) for each consecutive shot pair.
        """
        S, D = shot_self_clues.shape

        self_pairs = torch.cat([shot_self_clues[:-1], shot_self_clues[1:]], dim=-1)   # (S-1, 2D)
        ent_pairs = torch.cat([shot_ent_clues[:-1], shot_ent_clues[1:]], dim=-1)      # (S-1, 2D)
        pair_feats = torch.cat([self_pairs, ent_pairs], dim=-1)                        # (S-1, 4D)

        return self.boundary_head(pair_feats).squeeze(-1)  # (S-1,)
