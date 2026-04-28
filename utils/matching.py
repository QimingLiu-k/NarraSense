"""Hungarian matching utilities for detection and tracking."""

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between two sets of boxes.

    Args:
        boxes_a: (M, 4) boxes in [x1, y1, x2, y2].
        boxes_b: (N, 4) boxes in [x1, y1, x2, y2].

    Returns:
        IoU matrix (M, N).
    """
    M, N = len(boxes_a), len(boxes_b)
    if M == 0 or N == 0:
        return torch.zeros(M, N, device=boxes_a.device)

    a = boxes_a.unsqueeze(1).expand(M, N, 4)
    b = boxes_b.unsqueeze(0).expand(M, N, 4)

    inter_x1 = torch.max(a[..., 0], b[..., 0])
    inter_y1 = torch.max(a[..., 1], b[..., 1])
    inter_x2 = torch.min(a[..., 2], b[..., 2])
    inter_y2 = torch.min(a[..., 3], b[..., 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    union = area_a.unsqueeze(1) + area_b.unsqueeze(0) - inter_area + 1e-6
    return inter_area / union


def hungarian_match(
    pred_boxes: torch.Tensor,
    pred_embeds: torch.Tensor,
    track_boxes: torch.Tensor,
    track_embeds: torch.Tensor,
    lambda_embed: float = 0.5,
    iou_threshold: float = 0.1,
) -> tuple:
    """Hungarian matching between predicted detections and existing tracks.

    Cost matrix: -IoU(pred_box, track_box) + lambda_embed * (1 - cos_sim(embed))

    Args:
        pred_boxes:   (D, 4) predicted boxes [x1,y1,x2,y2].
        pred_embeds:  (D, E) predicted identity embeddings.
        track_boxes:  (T, 4) track boxes.
        track_embeds: (T, E) track embeddings.
        lambda_embed: Weight for embedding similarity.
        iou_threshold: Minimum IoU for a valid match.

    Returns:
        matched_det_ids (np.ndarray): Detection indices.
        matched_trk_ids (np.ndarray): Track indices.
        unmatched_dets (np.ndarray): Unmatched detection indices.
        unmatched_trks (np.ndarray): Unmatched track indices.
    """
    D, T = len(pred_boxes), len(track_boxes)
    if D == 0 or T == 0:
        return (
            np.empty((0,), int), np.empty((0,), int),
            np.arange(D), np.arange(T),
        )

    iou = iou_batch(pred_boxes, track_boxes)  # (D, T)

    # Cosine similarity for embeddings
    p_norm = torch.nn.functional.normalize(pred_embeds, dim=-1)
    t_norm = torch.nn.functional.normalize(track_embeds, dim=-1)
    cos_sim = p_norm @ t_norm.T  # (D, T)

    cost = -iou + lambda_embed * (1 - cos_sim)
    cost_np = cost.detach().cpu().numpy()

    row_ind, col_ind = linear_sum_assignment(cost_np)

    matched_mask = iou[row_ind, col_ind] >= iou_threshold
    matched_dets = row_ind[matched_mask.cpu().numpy()]
    matched_trks = col_ind[matched_mask.cpu().numpy()]

    unmatched_dets = np.setdiff1d(np.arange(D), matched_dets)
    unmatched_trks = np.setdiff1d(np.arange(T), matched_trks)

    return matched_dets, matched_trks, unmatched_dets, unmatched_trks
