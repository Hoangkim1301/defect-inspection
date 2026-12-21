"""Small U-Net with a torchvision ResNet18 encoder (torch required)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetResNet18(nn.Module):
    """Input (B,3,H,W) with H,W divisible by 32 -> logits (B,1,H,W)."""

    def __init__(self, pretrained: bool = True, n_classes: int = 1):
        super().__init__()
        try:
            enc = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        except TypeError:  # older torchvision
            enc = resnet18(pretrained=pretrained)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # /2, 64
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4  # /4 64, /8 128, /16 256, /32 512
        self.d4 = _block(512 + 256, 256)
        self.d3 = _block(256 + 128, 128)
        self.d2 = _block(128 + 64, 64)
        self.d1 = _block(64 + 64, 64)
        self.head = nn.Conv2d(64, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        e1 = self.l1(self.pool(s))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d4(torch.cat([up(e4, e3), e3], 1))
        d = self.d3(torch.cat([up(d, e2), e2], 1))
        d = self.d2(torch.cat([up(d, e1), e1], 1))
        d = self.d1(torch.cat([up(d, s), s], 1))
        return F.interpolate(self.head(d), size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_segmenter(name: str = "unet_resnet18", pretrained: bool = True) -> nn.Module:
    if name == "unet_resnet18":
        return UNetResNet18(pretrained=pretrained)
    raise ValueError(f"unknown segmenter {name!r}")
