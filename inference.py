"""NarraSense inference on a single movie video file.

Usage:
    python inference.py \
        --video path/to/movie.mp4 \
        --checkpoint output/narrasense_swin_t/checkpoint_best.pth \
        --output_dir results/
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchvision import transforms
from tqdm import tqdm

from models.narrasense import build_narrasense
from models.centrality import (
    NarrativeCentralityModule,
    temporal_frequency,
    spatial_prominence,
    co_occurrence_centrality,
    scene_diversity,
)
from utils.matching import hungarian_match


TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def parse_args():
    parser = argparse.ArgumentParser(description="NarraSense inference")
    parser.add_argument("--video", required=True, help="Path to movie video file")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--score_thresh", type=float, default=0.3)
    parser.add_argument("--frame_stride", type=int, default=1,
                        help="Process every N-th frame (default: 1 = all frames)")
    return parser.parse_args()


def preprocess_frame(frame: np.ndarray, img_size=(800, 1333)) -> torch.Tensor:
    """Resize and normalize a BGR frame."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (img_size[1], img_size[0]))
    return TRANSFORM(frame_rgb)


@torch.no_grad()
def run_inference(model, video_path, cfg, device, score_thresh, frame_stride, output_dir):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_area = H * W

    model.eval()
    img_size = tuple(cfg["data"]["img_size"])

    # Tracking state
    tracks = {}           # track_id -> {boxes: [], embeddings: [], frames: []}
    next_track_id = 0
    patience = cfg["inference"]["patience"]
    lost_counts = {}      # track_id -> frames since last seen

    # Accumulation for centrality
    detections_per_frame = []  # list of sets of track_ids
    boxes_per_frame = {}       # {frame_idx: {track_id: (x1,y1,x2,y2)}}
    cooccurrence = {}          # {(ti, tj): count}
    results = []

    prev_tensor = None
    frame_idx = 0

    pbar = tqdm(total=total_frames // frame_stride, desc="Processing frames")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        curr_tensor = preprocess_frame(frame, img_size).unsqueeze(0).to(device)

        if prev_tensor is not None:
            outputs = model(prev_tensor, curr_tensor)
        else:
            outputs = model(curr_tensor)

        # Detection results (last scale)
        cls_logits = outputs["cls_logits"][-1][0]  # (N, 1)
        pred_boxes = outputs["boxes"][-1][0]        # (N, 4) [cx,cy,w,h]
        embeddings = outputs["embeddings"][0]        # (N, D)
        scores = torch.sigmoid(cls_logits).squeeze(-1)

        keep = scores > score_thresh
        if keep.sum() == 0:
            detections_per_frame.append(set())
            prev_tensor = curr_tensor
            frame_idx += 1
            pbar.update(1)
            continue

        pred_boxes_k = pred_boxes[keep]   # [cx,cy,w,h] normalized
        embeds_k = embeddings[keep]
        scores_k = scores[keep]

        # Convert to [x1,y1,x2,y2] pixel coords for matching
        def cxcywh_to_xyxy(b, iw, ih):
            cx, cy, w, h = b[:, 0]*iw, b[:, 1]*ih, b[:, 2]*iw, b[:, 3]*ih
            return torch.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], dim=1)

        det_xyxy = cxcywh_to_xyxy(pred_boxes_k, W, H)

        # Build track tensors for matching
        track_ids = [tid for tid, t in tracks.items() if lost_counts.get(tid, 0) < patience]
        if track_ids:
            trk_boxes = torch.stack([torch.tensor(tracks[tid]["boxes"][-1]) for tid in track_ids]).to(device)
            trk_embeds = torch.stack([tracks[tid]["embeddings"][-1] for tid in track_ids]).to(device)
            matched_d, matched_t, unm_d, unm_t = hungarian_match(
                det_xyxy, embeds_k, trk_boxes, trk_embeds,
                lambda_embed=cfg["loss"]["lambda_embed"],
            )
        else:
            matched_d, matched_t = np.empty(0, int), np.empty(0, int)
            unm_d = np.arange(len(det_xyxy))
            unm_t = np.arange(len(track_ids))

        frame_track_ids = set()
        frame_boxes_map = {}

        # Update matched tracks
        for di, ti in zip(matched_d, matched_t):
            tid = track_ids[ti]
            box = det_xyxy[di].cpu().tolist()
            tracks[tid]["boxes"].append(box)
            tracks[tid]["embeddings"].append(embeds_k[di].detach())
            tracks[tid]["frames"].append(frame_idx)
            lost_counts[tid] = 0
            frame_track_ids.add(tid)
            frame_boxes_map[tid] = tuple(box)

        # Initialize new tracks
        for di in unm_d:
            box = det_xyxy[di].cpu().tolist()
            tracks[next_track_id] = {
                "boxes": [box],
                "embeddings": [embeds_k[di].detach()],
                "frames": [frame_idx],
            }
            lost_counts[next_track_id] = 0
            frame_track_ids.add(next_track_id)
            frame_boxes_map[next_track_id] = tuple(box)
            next_track_id += 1

        # Increment lost counts for unmatched tracks
        for ti in unm_t:
            tid = track_ids[ti]
            lost_counts[tid] = lost_counts.get(tid, 0) + 1

        # Update co-occurrence
        fids = list(frame_track_ids)
        for i in range(len(fids)):
            for j in range(i+1, len(fids)):
                key = (min(fids[i], fids[j]), max(fids[i], fids[j]))
                cooccurrence[key] = cooccurrence.get(key, 0) + 1

        detections_per_frame.append(frame_track_ids)
        boxes_per_frame[frame_idx] = frame_boxes_map

        results.append({
            "frame": frame_idx,
            "detections": [
                {
                    "track_id": tid,
                    "box": frame_boxes_map[tid],
                    "score": float(scores_k[di].item()) if di < len(scores_k) else 0.0,
                }
                for di, tid in enumerate([t for t in frame_track_ids])
            ]
        })

        prev_tensor = curr_tensor
        frame_idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()

    # Compute narrative centrality
    char_ids = list(tracks.keys())
    if char_ids:
        cent_model = model.module.centrality if hasattr(model, "module") else model.centrality
        feat_tensor = cent_model.compute_features(
            char_ids, detections_per_frame, boxes_per_frame,
            img_area, cooccurrence, scenes=[],  # scenes empty without segmentation in this demo
        ).to(device)
        nc_scores = cent_model(feat_tensor).cpu().tolist()
        ranking = sorted(zip(char_ids, nc_scores), key=lambda x: -x[1])
        print("\n=== Narrative Centrality Ranking ===")
        for rank, (tid, score) in enumerate(ranking[:10], 1):
            print(f"  #{rank}  Track {tid}: {score:.4f}")
    else:
        ranking = []

    # Save results
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tracking_results.json"
    with open(out_path, "w") as f:
        json.dump({"frames": results, "centrality_ranking": ranking}, f, indent=2)
    print(f"\nResults saved to {out_path}")


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_narrasense(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint: {args.checkpoint}")

    run_inference(model, args.video, cfg, device, args.score_thresh,
                  args.frame_stride, args.output_dir)


if __name__ == "__main__":
    main()


import numpy as np  # ensure numpy available for inline usage above
