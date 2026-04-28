"""Evaluation metrics for NarraSense.

Implements:
  - compute_ap: Average Precision for character detection (COCO-style)
  - compute_mota: Multiple Object Tracking Accuracy
  - compute_spearman: Spearman rank correlation for narrative centrality
  - compute_ndcg: NDCG@K for narrative centrality ranking
"""

from typing import List, Dict
import numpy as np
from scipy.stats import spearmanr


def compute_ap(
    pred_boxes: List[np.ndarray],
    pred_scores: List[np.ndarray],
    gt_boxes: List[np.ndarray],
    iou_thresholds: List[float] = None,
) -> Dict[str, float]:
    """Compute AP and AP50/AP75 for character detection.

    Args:
        pred_boxes:  Per-image list of (N, 4) predicted boxes [x1,y1,x2,y2].
        pred_scores: Per-image list of (N,) confidence scores.
        gt_boxes:    Per-image list of (M, 4) ground-truth boxes.
        iou_thresholds: IoU thresholds. Default: 0.50:0.05:0.95

    Returns:
        Dict with 'AP', 'AP50', 'AP75'.
    """
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.50, 1.00, 0.05).tolist()

    ap_per_thresh = []
    for iou_thr in iou_thresholds:
        ap_per_thresh.append(_compute_ap_single_thresh(
            pred_boxes, pred_scores, gt_boxes, iou_thr
        ))

    ap_values = np.array(ap_per_thresh)
    idx50 = iou_thresholds.index(0.50) if 0.50 in iou_thresholds else 0
    idx75 = iou_thresholds.index(0.75) if 0.75 in iou_thresholds else 4

    return {
        "AP": float(ap_values.mean()),
        "AP50": float(ap_values[idx50]),
        "AP75": float(ap_values[idx75]),
    }


def _compute_ap_single_thresh(pred_boxes, pred_scores, gt_boxes, iou_thr):
    """AP at a single IoU threshold using 11-point interpolation."""
    all_scores, all_tp, all_fp = [], [], []
    n_gt = sum(len(g) for g in gt_boxes)

    for preds, scores, gts in zip(pred_boxes, pred_scores, gt_boxes):
        if len(preds) == 0:
            continue
        order = np.argsort(-scores)
        preds, scores = preds[order], scores[order]
        matched = np.zeros(len(gts), dtype=bool)

        for pred in preds:
            all_scores.append(scores[0])
            if len(gts) == 0:
                all_tp.append(0); all_fp.append(1)
                continue
            ious = _iou_numpy(pred[None], gts)[0]
            best = ious.argmax()
            if ious[best] >= iou_thr and not matched[best]:
                matched[best] = True
                all_tp.append(1); all_fp.append(0)
            else:
                all_tp.append(0); all_fp.append(1)

    if not all_tp:
        return 0.0

    order = np.argsort(-np.array(all_scores))
    tp_cum = np.cumsum(np.array(all_tp)[order])
    fp_cum = np.cumsum(np.array(all_fp)[order])
    precision = tp_cum / (tp_cum + fp_cum + 1e-8)
    recall = tp_cum / (n_gt + 1e-8)

    # 11-point interpolated AP
    ap = 0.0
    for thr in np.linspace(0, 1, 11):
        p = precision[recall >= thr].max() if (recall >= thr).any() else 0.0
        ap += p / 11.0
    return ap


def _iou_numpy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    inter_x1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0])
    inter_y1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1])
    inter_x2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2])
    inter_y2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3])
    inter_w = np.maximum(0, inter_x2 - inter_x1)
    inter_h = np.maximum(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None] - inter + 1e-8
    return inter / union


def compute_mota(
    fp: int, fn: int, idsw: int, n_gt: int
) -> float:
    """Multiple Object Tracking Accuracy.

    MOTA = 1 - (FP + FN + IDSW) / GT

    Args:
        fp: False positives.
        fn: False negatives.
        idsw: Identity switches.
        n_gt: Total ground-truth detections.

    Returns:
        MOTA score.
    """
    if n_gt == 0:
        return 0.0
    return max(0.0, 1.0 - (fp + fn + idsw) / n_gt)


def compute_spearman(pred_ranks: List[float], gt_ranks: List[float]) -> float:
    """Spearman rank correlation between predicted and ground-truth rankings.

    Args:
        pred_ranks: Predicted centrality scores (higher = more central).
        gt_ranks:   Ground-truth cast order (lower index = more central).

    Returns:
        Spearman's rho in [-1, 1].
    """
    rho, _ = spearmanr(pred_ranks, gt_ranks)
    return float(rho) if not np.isnan(rho) else 0.0


def compute_ndcg(pred_ranks: List[float], gt_ranks: List[float], k: int = 5) -> float:
    """Normalized Discounted Cumulative Gain @ K.

    Args:
        pred_ranks: Predicted centrality scores (higher = more central).
        gt_ranks:   Ground-truth relevance (higher = more relevant).
        k: Cutoff.

    Returns:
        NDCG@K score in [0, 1].
    """
    pred_order = np.argsort(-np.array(pred_ranks))[:k]
    dcg = sum(
        gt_ranks[i] / np.log2(rank + 2)
        for rank, i in enumerate(pred_order)
    )
    ideal_order = np.argsort(-np.array(gt_ranks))[:k]
    idcg = sum(
        gt_ranks[i] / np.log2(rank + 2)
        for rank, i in enumerate(ideal_order)
    )
    return float(dcg / idcg) if idcg > 0 else 0.0
