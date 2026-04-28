"""Narrative-Aware Hierarchical Loss (NAHLoss).

L_total = L_det + alpha * L_MML + beta * L_scene + gamma * L_NCC

Components:
  L_det   — detection loss (focal + GIoU + L1)
  L_MML   — Motion Margin Loss (adaptive identity discrimination)
  L_scene — scene boundary loss (weighted BCE)
  L_NCC   — Narrative Centrality Contrastive Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Detection loss helpers
# ---------------------------------------------------------------------------

def sigmoid_focal_loss(pred: torch.Tensor, target: torch.Tensor,
                       alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """Focal loss for binary classification."""
    p = torch.sigmoid(pred)
    ce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * target + (1 - alpha) * (1 - target)
        loss = alpha_t * loss
    return loss.mean()


def giou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """Generalized IoU loss for boxes in [x1, y1, x2, y2] format."""
    # Intersection
    inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * \
                (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    gt_area = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0) * \
              (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)
    union_area = pred_area + gt_area - inter_area + 1e-6

    iou = inter_area / union_area

    # Enclosing box
    enc_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    enc_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    enc_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    enc_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
    enc_area = ((enc_x2 - enc_x1) * (enc_y2 - enc_y1)).clamp(min=1e-6)

    giou = iou - (enc_area - union_area) / enc_area
    return (1 - giou).mean()


class DetectionLoss(nn.Module):
    """Combined detection loss: focal + GIoU + L1.

    Uses Hungarian matching to assign predictions to ground-truth boxes.
    """

    def __init__(self, lambda_cls: float = 2.0, lambda_box: float = 5.0,
                 lambda_l1: float = 1.0):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        self.lambda_l1 = lambda_l1

    def _hungarian_match(self, pred_logits, pred_boxes, gt_boxes, gt_labels):
        """Simple cost-based Hungarian matching for a single image."""
        with torch.no_grad():
            # Classification cost
            prob = torch.sigmoid(pred_logits.squeeze(-1))  # (N,)
            cls_cost = -prob.unsqueeze(1).expand(-1, len(gt_labels))

            # L1 box cost
            l1_cost = torch.cdist(pred_boxes, gt_boxes, p=1)

            cost = self.lambda_cls * cls_cost + self.lambda_l1 * l1_cost
            row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
        return row_ind, col_ind

    def forward(self, cls_logits_list, boxes_list, gt_boxes_batch, gt_labels_batch):
        """
        Args:
            cls_logits_list: list of (B, N, num_classes) per scale.
            boxes_list: list of (B, N, 4) [cx,cy,w,h] normalized per scale.
            gt_boxes_batch: list of (num_gt, 4) per image.
            gt_labels_batch: list of (num_gt,) per image.

        Returns:
            Scalar detection loss.
        """
        total_loss = torch.tensor(0.0, device=cls_logits_list[0].device)

        # Use last scale predictions (finest after multi-scale enrichment)
        cls_logits = cls_logits_list[-1]
        boxes = boxes_list[-1]
        B = cls_logits.shape[0]

        for b in range(B):
            gt_b = gt_boxes_batch[b].to(cls_logits.device)
            lbl_b = gt_labels_batch[b].to(cls_logits.device)
            if len(gt_b) == 0:
                continue

            row_ind, col_ind = self._hungarian_match(
                cls_logits[b], boxes[b], gt_b, lbl_b
            )

            matched_pred_cls = cls_logits[b][row_ind]      # (M, 1)
            matched_gt_cls = lbl_b[col_ind].float().unsqueeze(-1)

            matched_pred_box = boxes[b][row_ind]            # (M, 4)
            matched_gt_box = gt_b[col_ind]

            focal = sigmoid_focal_loss(matched_pred_cls, matched_gt_cls)
            gious = giou_loss(matched_pred_box, matched_gt_box)
            l1 = F.l1_loss(matched_pred_box, matched_gt_box)

            total_loss = total_loss + (
                self.lambda_cls * focal +
                self.lambda_box * gious +
                self.lambda_l1 * l1
            )

        return total_loss / max(B, 1)


# ---------------------------------------------------------------------------
# Motion Margin Loss
# ---------------------------------------------------------------------------

class MotionMarginLoss(nn.Module):
    """Adaptive-margin metric learning loss for character re-identification.

    Margins scale with motion magnitude mu_j:
      m+_j = alpha_m * mu_j + beta_m
      m-_j = gamma_m * mu_j + delta_m

    Args:
        alpha_m, beta_m, gamma_m, delta_m: Margin parameters.
    """

    def __init__(self, alpha_m=0.15, beta_m=0.3, gamma_m=0.10, delta_m=0.8):
        super().__init__()
        self.alpha_m = alpha_m
        self.beta_m = beta_m
        self.gamma_m = gamma_m
        self.delta_m = delta_m

    def forward(
        self,
        emb_t: torch.Tensor,
        emb_t1: torch.Tensor,
        centers_t: torch.Tensor,
        centers_t1: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            emb_t:     (N, D) embeddings at frame t.
            emb_t1:    (N, D) embeddings at frame t+1 (same identity order).
            centers_t:  (N, 2) character center coordinates at frame t.
            centers_t1: (N, 2) character center coordinates at frame t+1.

        Returns:
            Scalar MMLoss.
        """
        N = emb_t.shape[0]
        if N == 0:
            return torch.tensor(0.0, device=emb_t.device)

        mu = torch.norm(centers_t1 - centers_t, dim=1)  # (N,) motion magnitude

        d_pos = torch.norm(emb_t - emb_t1, dim=1)       # (N,) positive pair dist

        # Hard negative per anchor: min dist to all other identities at t+1
        dist_mat = torch.cdist(emb_t, emb_t1)            # (N, N)
        mask = ~torch.eye(N, dtype=torch.bool, device=emb_t.device)
        d_neg = dist_mat[mask].view(N, N - 1).min(dim=1).values  # (N,)

        m_pos = self.alpha_m * mu + self.beta_m
        m_neg = self.gamma_m * mu + self.delta_m

        loss_pos = F.relu(d_pos - m_pos)
        loss_neg = F.relu(m_neg - d_neg)
        return (loss_pos + loss_neg).mean()


# ---------------------------------------------------------------------------
# Scene Boundary Loss
# ---------------------------------------------------------------------------

class SceneBoundaryLoss(nn.Module):
    """Weighted binary cross-entropy for scene boundary prediction."""

    def forward(self, logits: torch.Tensor, labels: torch.Tensor,
                weights: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            logits:  (S-1,) raw boundary logits.
            labels:  (S-1,) ground-truth binary labels.
            weights: (S-1,) optional per-position weights for class imbalance.

        Returns:
            Scalar BCE loss.
        """
        loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
        if weights is not None:
            loss = loss * weights
        return loss.mean()


# ---------------------------------------------------------------------------
# Narrative Centrality Contrastive Loss
# ---------------------------------------------------------------------------

class NarrativeCentralityContrastiveLoss(nn.Module):
    """Contrastive loss with centrality-modulated margins.

    L_NCC = sum_{P} (1 - s_ij)^2
          + sum_{N} max(0, s_ij - eta + Delta_ij)^2

    where Delta_ij = |NC(ci) - NC(cj)| modulates the negative margin.
    """

    def __init__(self, base_margin: float = 0.5):
        super().__init__()
        self.eta = base_margin

    def forward(
        self,
        embeddings: torch.Tensor,
        nc_scores: torch.Tensor,
        tier_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (N, D) character embeddings.
            nc_scores:  (N,) narrative centrality scores.
            tier_labels:(N,) integer narrative tier (0=background, 1=support, 2=lead).

        Returns:
            Scalar NCC loss.
        """
        N = embeddings.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=embeddings.device)

        # Pairwise cosine similarity
        emb_norm = F.normalize(embeddings, dim=-1)
        S = emb_norm @ emb_norm.T  # (N, N)

        # Centrality gap
        nc_diff = torch.abs(nc_scores.unsqueeze(1) - nc_scores.unsqueeze(0))  # (N, N)

        # Positive / negative masks
        tier_eq = tier_labels.unsqueeze(1) == tier_labels.unsqueeze(0)        # (N, N)
        pos_mask = tier_eq & ~torch.eye(N, dtype=torch.bool, device=embeddings.device)
        neg_mask = ~tier_eq

        loss_pos = ((1 - S[pos_mask]) ** 2).mean() if pos_mask.any() else torch.tensor(0.0)
        loss_neg = (F.relu(S[neg_mask] - self.eta + nc_diff[neg_mask]) ** 2).mean() \
            if neg_mask.any() else torch.tensor(0.0)

        return loss_pos + loss_neg


# ---------------------------------------------------------------------------
# NAHLoss: combined loss
# ---------------------------------------------------------------------------

class NAHLoss(nn.Module):
    """Narrative-Aware Hierarchical Loss.

    L_total = L_det + alpha * L_MML + beta * L_scene + gamma * L_NCC
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.2,
        lambda_cls: float = 2.0,
        lambda_box: float = 5.0,
        lambda_l1: float = 1.0,
        alpha_m: float = 0.15,
        beta_m: float = 0.3,
        gamma_m: float = 0.10,
        delta_m: float = 0.8,
        base_margin: float = 0.5,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.det_loss = DetectionLoss(lambda_cls, lambda_box, lambda_l1)
        self.mml_loss = MotionMarginLoss(alpha_m, beta_m, gamma_m, delta_m)
        self.scene_loss = SceneBoundaryLoss()
        self.ncc_loss = NarrativeCentralityContrastiveLoss(base_margin)

    def forward(self, outputs: dict, targets: dict) -> dict:
        """
        Args:
            outputs: dict from NarraSense.forward().
            targets: dict with keys:
                'gt_boxes'          — list of (num_gt, 4) per image
                'gt_labels'         — list of (num_gt,) per image
                'emb_t'             — (N, D) embeddings frame t
                'emb_t1'            — (N, D) embeddings frame t+1
                'centers_t'         — (N, 2) centers frame t
                'centers_t1'        — (N, 2) centers frame t+1
                'boundary_labels'   — (S-1,) scene boundary ground truth
                'boundary_weights'  — (S-1,) optional class-balance weights
                'nc_scores'         — (C,) narrative centrality scores
                'tier_labels'       — (C,) narrative tier labels

        Returns:
            Dict with individual and total losses.
        """
        loss_dict = {}

        # Detection loss
        l_det = self.det_loss(
            outputs["cls_logits"], outputs["boxes"],
            targets["gt_boxes"], targets["gt_labels"],
        )
        loss_dict["loss_det"] = l_det

        # Motion Margin Loss
        if "emb_t" in targets and "emb_t1" in targets:
            l_mml = self.mml_loss(
                targets["emb_t"], targets["emb_t1"],
                targets["centers_t"], targets["centers_t1"],
            )
            loss_dict["loss_mml"] = l_mml
        else:
            loss_dict["loss_mml"] = torch.tensor(0.0)

        # Scene Boundary Loss
        if "boundary_logits" in outputs and "boundary_labels" in targets:
            l_scene = self.scene_loss(
                outputs["boundary_logits"],
                targets["boundary_labels"],
                targets.get("boundary_weights"),
            )
            loss_dict["loss_scene"] = l_scene
        else:
            loss_dict["loss_scene"] = torch.tensor(0.0)

        # Narrative Centrality Contrastive Loss
        if "centrality" in outputs and "tier_labels" in targets:
            l_ncc = self.ncc_loss(
                outputs["embeddings"][:, 0],  # use first-query embeddings as proxy
                outputs["centrality"],
                targets["tier_labels"],
            )
            loss_dict["loss_ncc"] = l_ncc
        else:
            loss_dict["loss_ncc"] = torch.tensor(0.0)

        loss_dict["loss_total"] = (
            loss_dict["loss_det"]
            + self.alpha * loss_dict["loss_mml"]
            + self.beta  * loss_dict["loss_scene"]
            + self.gamma * loss_dict["loss_ncc"]
        )
        return loss_dict
