"""Narrative Centrality Computation.

Computes multi-dimensional narrative centrality scores:
  TF  - Temporal Frequency
  SP  - Spatial Prominence
  CC  - Co-occurrence Centrality (eigenvector centrality)
  SD  - Scene Diversity

A learnable MLP combines these into a final NC score.
See Section III-E of the paper.
"""

import torch
import torch.nn as nn
import numpy as np

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def temporal_frequency(char_id: int, detections_per_frame: list) -> float:
    """Fraction of frames in which character char_id appears.

    Args:
        char_id (int): Character identity index.
        detections_per_frame (list[set]): List of sets of character IDs per frame.

    Returns:
        TF score in [0, 1].
    """
    T = len(detections_per_frame)
    count = sum(1 for d in detections_per_frame if char_id in d)
    return count / T if T > 0 else 0.0


def spatial_prominence(char_id: int, boxes_per_frame: dict, img_area: float) -> float:
    """Average normalized bounding box area.

    Args:
        char_id (int): Character identity index.
        boxes_per_frame (dict): {frame_idx: {char_id: (x1, y1, x2, y2)}}.
        img_area (float): H * W of the image.

    Returns:
        SP score in [0, 1].
    """
    areas = []
    for frame_boxes in boxes_per_frame.values():
        if char_id in frame_boxes:
            x1, y1, x2, y2 = frame_boxes[char_id]
            areas.append((x2 - x1) * (y2 - y1) / img_area)
    return float(np.mean(areas)) if areas else 0.0


def co_occurrence_centrality(char_ids: list, cooccurrence_counts: dict) -> dict:
    """Eigenvector centrality from the character co-occurrence graph.

    Args:
        char_ids (list[int]): All character IDs.
        cooccurrence_counts (dict): {(ci, cj): count} co-occurrence weights.

    Returns:
        Dict mapping char_id -> centrality score.
    """
    if not HAS_NETWORKX:
        return {c: 0.0 for c in char_ids}
    G = nx.Graph()
    G.add_nodes_from(char_ids)
    for (ci, cj), w in cooccurrence_counts.items():
        G.add_edge(ci, cj, weight=w)
    try:
        return nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        return {c: 1.0 / len(char_ids) for c in char_ids}


def scene_diversity(char_id: int, scenes: list) -> float:
    """Fraction of scenes in which character char_id appears.

    Args:
        char_id (int): Character identity index.
        scenes (list[set]): Each set contains character IDs appearing in that scene.

    Returns:
        SD score in [0, 1].
    """
    if not scenes:
        return 0.0
    count = sum(1 for s in scenes if char_id in s)
    return count / len(scenes)


class NarrativeCentralityModule(nn.Module):
    """Learnable combination of TF, SP, CC, SD into a final NC score.

    A two-layer MLP (hidden_size=32, ReLU) maps the 4-dim feature vector
    to a scalar centrality score. Trained with a pairwise ranking loss.

    Args:
        hidden_size (int): MLP hidden layer size.
    """

    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (num_chars, 4) stacked [TF, SP, CC, SD] per character.

        Returns:
            Centrality scores (num_chars,).
        """
        return self.mlp(features).squeeze(-1)

    def compute_features(
        self,
        char_ids: list,
        detections_per_frame: list,
        boxes_per_frame: dict,
        img_area: float,
        cooccurrence_counts: dict,
        scenes: list,
    ) -> torch.Tensor:
        """Build the (num_chars, 4) feature matrix from tracking/detection results.

        Args:
            char_ids: Unique character identities.
            detections_per_frame: List of sets of char IDs per frame.
            boxes_per_frame: {frame: {char_id: box}}.
            img_area: H * W.
            cooccurrence_counts: {(ci, cj): count}.
            scenes: List of sets of char IDs per scene.

        Returns:
            Feature tensor (num_chars, 4).
        """
        cc_scores = co_occurrence_centrality(char_ids, cooccurrence_counts)

        rows = []
        for c in char_ids:
            tf = temporal_frequency(c, detections_per_frame)
            sp = spatial_prominence(c, boxes_per_frame, img_area)
            cc = cc_scores.get(c, 0.0)
            sd = scene_diversity(c, scenes)
            rows.append([tf, sp, cc, sd])

        return torch.tensor(rows, dtype=torch.float32)
