"""MovieNet dataset loader for NarraSense.

Expected directory layout (see README for download instructions):
  data/movienet/
    frames/<movie_id>/<frame_id>.jpg
    annotations/character/<movie_id>.json    # bounding boxes
    annotations/scene/<movie_id>.json        # scene boundaries
    annotations/cast/<movie_id>.json         # IMDb cast order rankings
    splits/train.txt | val.txt | test.txt    # movie ID lists
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class MovieNetDataset(Dataset):
    """MovieNet dataset for NarraSense training and evaluation.

    Each sample consists of a consecutive frame pair (t, t+1) from the same
    movie, together with character annotations, scene boundaries, and cast
    rankings needed to compute NAHLoss.

    Args:
        root (str): Path to the MovieNet data root.
        split_file (str): Path to the split list (one movie ID per line).
        img_size (tuple): Target image size (H, W) after resizing.
        augment (bool): Apply training augmentations.
        max_frames_per_movie (int): Cap frames sampled per movie per epoch.
    """

    def __init__(
        self,
        root: str,
        split_file: str,
        img_size: Tuple[int, int] = (800, 1333),
        augment: bool = False,
        max_frames_per_movie: int = 2000,
    ):
        self.root = Path(root)
        self.img_size = img_size
        self.augment = augment
        self.max_frames_per_movie = max_frames_per_movie

        with open(split_file) as f:
            self.movie_ids = [l.strip() for l in f if l.strip()]

        # Build index: list of (movie_id, frame_idx) pairs
        self.samples = self._build_index()

        self.transform = self._build_transform(img_size, augment)

    def _build_index(self) -> List[Tuple[str, int]]:
        samples = []
        for mid in self.movie_ids:
            frame_dir = self.root / "frames" / mid
            if not frame_dir.exists():
                continue
            frame_files = sorted(frame_dir.glob("*.jpg"))
            # Each sample is a consecutive pair (t, t+1); cap per movie
            n = min(len(frame_files) - 1, self.max_frames_per_movie)
            for i in range(n):
                samples.append((mid, i))
        return samples

    @staticmethod
    def _build_transform(img_size, augment):
        ops = [transforms.Resize(img_size)]
        if augment:
            ops += [
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
                ),
            ]
        ops += [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ]
        return transforms.Compose(ops)

    def _load_frame(self, movie_id: str, frame_idx: int) -> torch.Tensor:
        frame_dir = self.root / "frames" / movie_id
        frame_files = sorted(frame_dir.glob("*.jpg"))
        img = Image.open(frame_files[frame_idx]).convert("RGB")
        return self.transform(img)

    def _load_annotations(self, movie_id: str, frame_idx: int) -> Dict:
        """Load bounding boxes and identity labels for a single frame."""
        ann_path = self.root / "annotations" / "character" / f"{movie_id}.json"
        if not ann_path.exists():
            return {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
        with open(ann_path) as f:
            ann = json.load(f)
        frame_key = str(frame_idx)
        if frame_key not in ann:
            return {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
        boxes, labels = [], []
        for det in ann[frame_key]:
            boxes.append(det["bbox"])  # [x, y, w, h]
            labels.append(det["char_id"])
        boxes = torch.tensor(boxes, dtype=torch.float32)
        if len(boxes):
            # Convert [x, y, w, h] -> [cx, cy, w, h] normalized
            H, W = self.img_size
            boxes[:, 0] = (boxes[:, 0] + boxes[:, 2] / 2) / W
            boxes[:, 1] = (boxes[:, 1] + boxes[:, 3] / 2) / H
            boxes[:, 2] /= W
            boxes[:, 3] /= H
        return {
            "boxes": boxes,
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def _load_cast_ranking(self, movie_id: str) -> Dict:
        rank_path = self.root / "annotations" / "cast" / f"{movie_id}.json"
        if not rank_path.exists():
            return {}
        with open(rank_path) as f:
            return json.load(f)  # {char_id: rank}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        movie_id, frame_idx = self.samples[idx]

        frame_t = self._load_frame(movie_id, frame_idx)
        frame_t1 = self._load_frame(movie_id, frame_idx + 1)

        ann_t = self._load_annotations(movie_id, frame_idx)
        ann_t1 = self._load_annotations(movie_id, frame_idx + 1)
        cast = self._load_cast_ranking(movie_id)

        return {
            "frame_t":  frame_t,
            "frame_t1": frame_t1,
            "gt_boxes":   ann_t["boxes"],
            "gt_labels":  ann_t["labels"],
            "gt_boxes_t1":  ann_t1["boxes"],
            "gt_labels_t1": ann_t1["labels"],
            "cast_ranking": cast,
            "movie_id": movie_id,
            "frame_idx": frame_idx,
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate: stack tensors, keep variable-length lists as lists."""
    frames_t  = torch.stack([b["frame_t"]  for b in batch])
    frames_t1 = torch.stack([b["frame_t1"] for b in batch])
    gt_boxes   = [b["gt_boxes"]   for b in batch]
    gt_labels  = [b["gt_labels"]  for b in batch]
    return {
        "frames_t":  frames_t,
        "frames_t1": frames_t1,
        "gt_boxes":  gt_boxes,
        "gt_labels": gt_labels,
        "meta": [{"movie_id": b["movie_id"], "frame_idx": b["frame_idx"]} for b in batch],
    }


def build_dataloader(cfg: dict, split: str = "train") -> DataLoader:
    """Build a DataLoader from config.

    Args:
        cfg: Full config dict.
        split: 'train' | 'val' | 'test'

    Returns:
        DataLoader instance.
    """
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    split_file_key = f"{split}_split"
    split_file = os.path.join(data_cfg["root"], data_cfg[split_file_key])

    dataset = MovieNetDataset(
        root=data_cfg["root"],
        split_file=split_file,
        img_size=tuple(data_cfg["img_size"]),
        augment=(split == "train"),
    )

    return DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=(split == "train"),
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=(split == "train"),
    )
