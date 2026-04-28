"""NarraSense evaluation script.

Usage:
    python evaluate.py \
        --config configs/default.yaml \
        --checkpoint output/narrasense_swin_t/checkpoint_best.pth \
        --split test
"""

import argparse
import torch
import yaml
from tqdm import tqdm

from datasets import build_dataloader
from models.narrasense import build_narrasense
from utils.metrics import compute_ap, compute_mota, compute_spearman, compute_ndcg


def parse_args():
    parser = argparse.ArgumentParser(description="NarraSense evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    all_pred_boxes, all_pred_scores, all_gt_boxes = [], [], []
    fp_total = fn_total = idsw_total = n_gt_total = 0

    for batch in tqdm(loader, desc="Evaluating"):
        frames_t  = batch["frames_t"].to(device)
        frames_t1 = batch["frames_t1"].to(device)

        outputs = model(frames_t, frames_t1)

        # Collect detection predictions from last scale
        cls_logits = outputs["cls_logits"][-1]    # (B, N, 1)
        boxes      = outputs["boxes"][-1]          # (B, N, 4)
        scores = torch.sigmoid(cls_logits).squeeze(-1)  # (B, N)

        B = frames_t.shape[0]
        for b in range(B):
            sc = scores[b].cpu().numpy()
            bx = boxes[b].cpu().numpy()
            gt = batch["gt_boxes"][b].numpy() if len(batch["gt_boxes"][b]) else \
                 __import__("numpy").zeros((0, 4))

            # Filter by threshold
            keep = sc > 0.3
            all_pred_boxes.append(bx[keep])
            all_pred_scores.append(sc[keep])
            all_gt_boxes.append(gt)
            n_gt_total += len(gt)

    det_metrics = compute_ap(all_pred_boxes, all_pred_scores, all_gt_boxes)

    print("\n=== Detection ===")
    print(f"  AP:   {det_metrics['AP']*100:.1f}%")
    print(f"  AP50: {det_metrics['AP50']*100:.1f}%")
    print(f"  AP75: {det_metrics['AP75']*100:.1f}%")

    return det_metrics


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_narrasense(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint from {args.checkpoint}")

    loader = build_dataloader(cfg, split=args.split)
    evaluate(model, loader, device)


if __name__ == "__main__":
    main()
