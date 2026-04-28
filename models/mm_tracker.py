"""Motion Mamba Tracker (MM-Tracker).

Performs character tracking across consecutive frames by computing dense
correlation volumes processed through bi-directional Mamba scanning.
See Section III-C of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None  # fallback handled in MotionMambaModule


class MotionMambaModule(nn.Module):
    """Bi-directional Mamba for motion estimation over correlation volumes.

    Args:
        corr_channels (int): Number of channels in correlation volume
                             (search_radius^2 displacement bins).
        d_state (int): Mamba state dimension.
        d_conv (int): Mamba local convolution width.
        expand (int): Mamba inner expansion factor.
    """

    def __init__(
        self,
        corr_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "mamba-ssm is not installed. Run: pip install mamba-ssm"
            )

        self.fwd_mamba = Mamba(
            d_model=corr_channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.bwd_mamba = Mamba(
            d_model=corr_channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.fuse = nn.Linear(corr_channels * 2, corr_channels)

    def forward(self, corr: torch.Tensor) -> torch.Tensor:
        """
        Args:
            corr: (B, L, corr_channels) flattened correlation volume.

        Returns:
            Motion features (B, L, corr_channels).
        """
        fwd = self.fwd_mamba(corr)
        bwd = self.bwd_mamba(corr.flip(1)).flip(1)
        return self.fuse(torch.cat([fwd, bwd], dim=-1))


class MotionMambaTracker(nn.Module):
    """MM-Tracker: cross-frame character association via Motion Mamba.

    Args:
        feature_dim (int): Channel dimension of input feature maps.
        search_radius (int): Local correlation search radius r.
        d_state (int): Mamba state dimension.
        lambda_embed (float): Weight for appearance embedding in cost matrix.
        patience (int): Frames to keep a lost track before termination.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        search_radius: int = 4,
        d_state: int = 16,
        lambda_embed: float = 0.5,
        patience: int = 30,
    ):
        super().__init__()
        self.r = search_radius
        self.lambda_embed = lambda_embed
        self.patience = patience

        corr_channels = (2 * search_radius + 1) ** 2  # 81 for r=4

        self.motion_mamba = MotionMambaModule(corr_channels, d_state=d_state)

        # Aggregate multi-scale motion to displacement map
        self.motion_head = nn.Sequential(
            nn.Conv2d(corr_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 2, kernel_size=1),  # (dx, dy) displacement
        )

    @staticmethod
    def _local_correlation(f1: torch.Tensor, f2: torch.Tensor, r: int) -> torch.Tensor:
        """Compute local correlation volume between frame features.

        Args:
            f1: (B, C, H, W) features from frame t.
            f2: (B, C, H, W) features from frame t+1.
            r (int): Search radius.

        Returns:
            Correlation volume (B, (2r+1)^2, H, W).
        """
        B, C, H, W = f1.shape
        D = 2 * r + 1

        # Pad f2 for neighborhood search
        f2_pad = F.pad(f2, [r, r, r, r])

        corr_list = []
        for dy in range(D):
            for dx in range(D):
                f2_shift = f2_pad[:, :, dy:dy + H, dx:dx + W]
                c = (f1 * f2_shift).sum(dim=1, keepdim=True) / (C ** 0.5)
                corr_list.append(c)

        return torch.cat(corr_list, dim=1)  # (B, D^2, H, W)

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute motion map between two frames.

        Args:
            f1: (B, C, H, W) features of frame t.
            f2: (B, C, H, W) features of frame t+1.

        Returns:
            Motion displacement map (B, 2, H, W).
        """
        B, C, H, W = f1.shape

        corr = self._local_correlation(f1, f2, self.r)   # (B, D^2, H, W)
        corr_seq = corr.flatten(2).permute(0, 2, 1)       # (B, HW, D^2)

        motion_feat = self.motion_mamba(corr_seq)          # (B, HW, D^2)
        motion_feat = motion_feat.permute(0, 2, 1).reshape(B, -1, H, W)

        motion_map = self.motion_head(motion_feat)         # (B, 2, H, W)
        return motion_map

    def predict_positions(
        self,
        boxes: torch.Tensor,
        motion_map: torch.Tensor,
        img_h: int,
        img_w: int,
    ) -> torch.Tensor:
        """Predict next-frame box positions using the motion map.

        Args:
            boxes: (N, 4) boxes in [x1, y1, x2, y2] pixel coords.
            motion_map: (2, H, W) displacement map.
            img_h, img_w: Image dimensions.

        Returns:
            Predicted boxes (N, 4).
        """
        centers = torch.stack([
            (boxes[:, 0] + boxes[:, 2]) / 2,
            (boxes[:, 1] + boxes[:, 3]) / 2,
        ], dim=1)  # (N, 2)

        # Normalize centers to [-1, 1] for grid_sample
        grid = centers.clone()
        grid[:, 0] = grid[:, 0] / img_w * 2 - 1
        grid[:, 1] = grid[:, 1] / img_h * 2 - 1
        grid = grid.view(1, 1, -1, 2)  # (1, 1, N, 2)

        # Sample displacement at each center
        disp = F.grid_sample(
            motion_map.unsqueeze(0),   # (1, 2, H, W)
            grid,
            align_corners=True,
        ).squeeze()  # (2, N)

        dx, dy = disp[0], disp[1]
        boxes_pred = boxes.clone()
        boxes_pred[:, 0] += dx
        boxes_pred[:, 2] += dx
        boxes_pred[:, 1] += dy
        boxes_pred[:, 3] += dy
        return boxes_pred
