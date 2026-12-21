"""PatchCore (Roth et al., 2022), compact re-implementation. Requires torch + torchvision.

Pipeline: WideResNet50 layer2+layer3 patch features (3x3 local average pooling, layer3 upsampled,
channel-reduced) -> greedy coreset memory bank -> nearest-neighbour distance as anomaly score.
Simplifications vs. the paper: no reweighting of the image score, brute-force kNN (k=1).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision.models import wide_resnet50_2


def _wrn50(pretrained: bool):
    if not pretrained:  # random weights: only for tests/smoke runs
        return wide_resnet50_2(weights=None)
    try:  # torchvision >= 0.13 accepts the weight name as a string
        return wide_resnet50_2(weights="IMAGENET1K_V1")
    except TypeError:  # older torchvision
        return wide_resnet50_2(pretrained=True)


class PatchCore:
    def __init__(self, device: str = "cpu", coreset_ratio: float = 0.1, out_dim: int = 1024,
                 sigma: float = 4.0, seed: int = 0, pretrained: bool = True):
        self.device = torch.device(device)
        self.coreset_ratio, self.out_dim, self.sigma, self.seed = coreset_ratio, out_dim, sigma, seed
        net = _wrn50(pretrained)
        self.net = net.eval().to(self.device)
        self.bank: torch.Tensor | None = None
        self.map_hw: tuple[int, int] | None = None

    @torch.no_grad()
    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) -> (B, h*w, out_dim), with h,w = H/8."""
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l2 = n.layer2(n.layer1(x))
        l3 = n.layer3(l2)
        l2, l3 = (F.avg_pool2d(f, 3, 1, 1) for f in (l2, l3))
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], 1)  # (B,1536,h,w)
        b, c, h, w = f.shape
        self.map_hw = (h, w)
        f = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return F.adaptive_avg_pool1d(f, self.out_dim)

    def _coreset(self, feats: torch.Tensor) -> torch.Tensor:
        """Greedy k-center selection on a random projection (speed), returns selected features."""
        n = feats.shape[0]
        k = max(1, int(n * self.coreset_ratio))
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        proj = torch.randn(feats.shape[1], 128, generator=g).to(feats.device)
        z = feats @ proj
        sel = [int(torch.randint(n, (1,), generator=g))]
        dist = torch.cdist(z, z[sel[-1]][None]).squeeze(1)
        for _ in range(k - 1):
            i = int(torch.argmax(dist))
            sel.append(i)
            dist = torch.minimum(dist, torch.cdist(z, z[i][None]).squeeze(1))
        return feats[torch.tensor(sel, device=feats.device)]

    def fit(self, images: np.ndarray, batch_size: int = 16) -> None:
        """images: (N,3,H,W) float32 normalised (train/good only)."""
        feats = []
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(images[i : i + batch_size]).to(self.device)
            feats.append(self._features(x).reshape(-1, self.out_dim))
        self.bank = self._coreset(torch.cat(feats))

    @torch.no_grad()
    def predict(self, images: np.ndarray, batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Returns (image_scores (N,), anomaly_maps (N,H,W) at input resolution)."""
        assert self.bank is not None, "call fit() first"
        maps, scores = [], []
        H, W = images.shape[-2:]
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(images[i : i + batch_size]).to(self.device)
            f = self._features(x)  # (B,hw,D)
            d = torch.stack([torch.cdist(fi, self.bank).min(1).values for fi in f])  # (B,hw)
            m = d.reshape(len(x), 1, *self.map_hw)
            m = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            m = np.stack([gaussian_filter(a, sigma=self.sigma) for a in m])
            maps.append(m)
            scores.append(m.reshape(len(m), -1).max(1))
        return np.concatenate(scores), np.concatenate(maps)
