"""NarraSense training script.

Usage (single-node, 4 GPUs):
    python -m torch.distributed.launch --nproc_per_node=4 train.py \
        --config configs/default.yaml \
        --output_dir output/narrasense_swin_t
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import yaml

from datasets import build_dataloader
from losses import NAHLoss
from models import NarraSense
from models.narrasense import build_narrasense


def parse_args():
    parser = argparse.ArgumentParser(description="NarraSense training")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output_dir", default="output/narrasense")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--local_rank", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_optimizer(model: torch.nn.Module, cfg: dict):
    train_cfg = cfg["training"]
    param_groups = [
        {"params": model.backbone.parameters(), "lr": train_cfg["lr"] * 0.1},
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" not in n], "lr": train_cfg["lr"]},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    train_cfg = cfg["training"]
    total_steps = train_cfg["epochs"] * steps_per_epoch
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )


def save_checkpoint(model, optimizer, scheduler, epoch, path):
    state = {
        "epoch": epoch,
        "model": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    torch.save(state, path)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, writer, rank):
    model.train()
    total_loss = 0.0
    start = time.time()

    for step, batch in enumerate(loader):
        frames_t  = batch["frames_t"].to(device)
        frames_t1 = batch["frames_t1"].to(device)
        gt_boxes  = batch["gt_boxes"]
        gt_labels = batch["gt_labels"]

        targets = {
            "gt_boxes":  gt_boxes,
            "gt_labels": gt_labels,
        }

        outputs = model(frames_t, frames_t1)
        loss_dict = criterion(outputs, targets)
        loss = loss_dict["loss_total"]

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if rank == 0 and step % 50 == 0:
            global_step = epoch * len(loader) + step
            writer.add_scalar("train/loss_total", loss.item(), global_step)
            writer.add_scalar("train/loss_det", loss_dict["loss_det"].item(), global_step)
            writer.add_scalar("train/loss_mml", loss_dict["loss_mml"].item(), global_step)
            writer.add_scalar("train/loss_scene", loss_dict["loss_scene"].item(), global_step)
            print(
                f"Epoch [{epoch}] Step [{step}/{len(loader)}] "
                f"Loss: {loss.item():.4f} "
                f"Det: {loss_dict['loss_det'].item():.4f} "
                f"MML: {loss_dict['loss_mml'].item():.4f} "
                f"Time: {time.time()-start:.1f}s"
            )
            start = time.time()

    return total_loss / len(loader)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # Distributed setup
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        rank = dist.get_rank()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        local_rank = 0
        rank = 0

    set_seed(cfg["training"]["seed"] + rank)

    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(output_dir / "logs")
    else:
        writer = None

    # Build components
    model = build_narrasense(cfg).to(device)
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    criterion = NAHLoss(
        alpha=cfg["loss"]["alpha"],
        beta=cfg["loss"]["beta"],
        gamma=cfg["loss"]["gamma"],
        lambda_cls=cfg["loss"]["lambda_cls"],
        lambda_box=cfg["loss"]["lambda_box"],
        lambda_l1=cfg["loss"]["lambda_l1"],
        alpha_m=cfg["loss"]["alpha_m"],
        beta_m=cfg["loss"]["beta_m"],
        gamma_m=cfg["loss"]["gamma_m"],
        delta_m=cfg["loss"]["delta_m"],
        base_margin=cfg["loss"]["ncc_base_margin"],
    ).to(device)

    train_loader = build_dataloader(cfg, split="train")
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        (model.module if hasattr(model, "module") else model).load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        if rank == 0:
            print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        if dist.is_initialized():
            train_loader.sampler.set_epoch(epoch)

        avg_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch, writer, rank
        )

        if rank == 0:
            print(f"Epoch [{epoch}] avg loss: {avg_loss:.4f}")
            if (epoch + 1) % cfg["training"]["save_interval"] == 0:
                save_checkpoint(
                    model, optimizer, scheduler, epoch,
                    output_dir / f"checkpoint_epoch{epoch:03d}.pth"
                )
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                output_dir / "checkpoint_last.pth"
            )

    if rank == 0:
        writer.close()


if __name__ == "__main__":
    main()
