"""Backbone + FPN builder for NarraSense.

Supports ResNet-50, ResNet-101, and Swin-T backbones with a Feature
Pyramid Network (FPN) producing multi-scale features at strides {8,16,32}.
"""

import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.ops as tvops

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class FPN(nn.Module):
    """Lightweight Feature Pyramid Network.

    Args:
        in_channels (list[int]): Channel dims of backbone outputs (C3, C4, C5).
        out_channels (int): Uniform output channel dim (default: 256).
    """

    def __init__(self, in_channels: list, out_channels: int = 256):
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        self.output = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels
        ])

    def forward(self, features: list) -> list:
        """
        Args:
            features: [C3, C4, C5] feature maps (coarse -> fine reversed).

        Returns:
            [P3, P4, P5] FPN outputs, fine to coarse (stride 8, 16, 32).
        """
        laterals = [lat(f) for lat, f in zip(self.lateral, features)]

        # Top-down path
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] += nn.functional.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )

        return [out(lat) for out, lat in zip(self.output, laterals)]


class ResNetBackbone(nn.Module):
    """ResNet backbone extracting C3, C4, C5 feature maps."""

    def __init__(self, name: str = "resnet50", pretrained: bool = True):
        super().__init__()
        if name == "resnet50":
            base = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT if pretrained else None)
            self.out_channels = [512, 1024, 2048]
        elif name == "resnet101":
            base = tvm.resnet101(weights=tvm.ResNet101_Weights.DEFAULT if pretrained else None)
            self.out_channels = [512, 1024, 2048]
        else:
            raise ValueError(f"Unknown ResNet variant: {name}")

        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2  # C3: stride 8
        self.layer3 = base.layer3  # C4: stride 16
        self.layer4 = base.layer4  # C5: stride 32

    def forward(self, x: torch.Tensor) -> list:
        x = self.layer0(x)
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c3, c4, c5]


class SwinTBackbone(nn.Module):
    """Swin-T backbone via timm, extracting C3, C4, C5 feature maps."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if not HAS_TIMM:
            raise ImportError("timm is required for Swin-T. Run: pip install timm")

        self.model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),  # stride 8, 16, 32
        )
        self.out_channels = self.model.feature_info.channels()

    def forward(self, x: torch.Tensor) -> list:
        return self.model(x)  # [C3, C4, C5]


def build_backbone(name: str = "swin_t", pretrained: bool = True, fpn_out_channels: int = 256):
    """Build backbone + FPN.

    Args:
        name: 'swin_t' | 'resnet50' | 'resnet101'
        pretrained: Load ImageNet pre-trained weights.
        fpn_out_channels: FPN output channel dimension.

    Returns:
        backbone (nn.Module), fpn (FPN), out_channels (int)
    """
    if name == "swin_t":
        backbone = SwinTBackbone(pretrained)
    elif name in ("resnet50", "resnet101"):
        backbone = ResNetBackbone(name, pretrained)
    else:
        raise ValueError(f"Unknown backbone: {name}")

    fpn = FPN(backbone.out_channels, out_channels=fpn_out_channels)
    return backbone, fpn, fpn_out_channels
