"""EfficientAD-style student-teacher anomaly detector (re-implementation, requires torch).

Reference: Batzner et al., "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level
Latencies", WACV 2024. This is NOT the official code and NOT guaranteed to reproduce the paper;
deviations are listed here so results are reported honestly:

- Teacher: a patch description network (PDN). The paper distils it from a large ImageNet-pretrained
  network on ImageNet. Here the teacher is either loaded from a state_dict (`teacher_weights`,
  e.g. converted official weights; check their licence) or distilled from torchvision's WideResNet50
  features on the *normal training images of the category* (`distill_steps`), which is an
  approximation.
- Autoencoder: simplified (strided conv encoder with a 1x1 bottleneck, conv decoder).
- ImageNet penalty: optional (`penalty_dir`, a folder of generic images); skipped when not given.
- PDN layer sizes follow my recollection of the paper (verify against the paper before comparing).
- Training length (`steps`) is a compute budget, not the paper's setting.
Normalisation of the two maps uses quantiles of a held-out fraction of the normal *training* images.
"""
from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def make_pdn(out_channels: int = 384, size: str = "small") -> nn.Sequential:
    c = (128, 256, 256) if size == "small" else (256, 512, 512)
    layers: list[nn.Module] = [
        nn.Conv2d(3, c[0], 4, padding=3), nn.ReLU(inplace=True), nn.AvgPool2d(2, 2, padding=1),
        nn.Conv2d(c[0], c[1], 4, padding=3), nn.ReLU(inplace=True), nn.AvgPool2d(2, 2, padding=1),
    ]
    if size == "medium":
        layers += [nn.Conv2d(c[1], c[2], 1), nn.ReLU(inplace=True)]
    layers += [
        nn.Conv2d(c[1] if size == "small" else c[2], c[2], 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(c[2], out_channels, 4), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 1),
    ]
    return nn.Sequential(*layers)


class AutoEncoder(nn.Module):
    """Global bottleneck autoencoder; output is resized to the PDN feature map size."""

    def __init__(self, out_channels: int = 384, latent: int = 64):
        super().__init__()
        ch = [3, 32, 32, 64, 64, 64]
        enc = []
        for a, b in pairwise(ch):
            enc += [nn.Conv2d(a, b, 4, stride=2, padding=1), nn.ReLU(inplace=True)]
        self.encoder = nn.Sequential(*enc, nn.AdaptiveAvgPool2d(1), nn.Conv2d(64, latent, 1))
        self.decoder = nn.Sequential(
            nn.Conv2d(latent, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        z = self.encoder(F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False))
        z = F.interpolate(z, size=(max(1, out_hw[0] // 4), max(1, out_hw[1] // 4)), mode="nearest")
        h = self.decoder(z)
        return F.interpolate(h, size=out_hw, mode="bilinear", align_corners=False)


class EfficientAD:
    def __init__(
        self, device: str = "cpu", seed: int = 0, pdn_size: str = "small", out_channels: int = 384,
        steps: int = 10000, batch_size: int = 1, lr: float = 1e-4, weight_decay: float = 1e-5,
        hard_quantile: float = 0.999, val_fraction: float = 0.1, q_low: float = 0.9,
        q_high: float = 0.995, teacher_weights: str | None = None, distill_steps: int = 2000,
        penalty_dir: str | None = None, pretrained: bool = True,
    ):
        self.device = torch.device(device)
        self.seed, self.steps, self.batch_size, self.lr = seed, steps, batch_size, lr
        self.wd, self.hard_q, self.val_fraction = weight_decay, hard_quantile, val_fraction
        self.q_low, self.q_high = q_low, q_high
        self.out_ch, self.distill_steps, self.pretrained = out_channels, distill_steps, pretrained
        self.teacher_weights, self.penalty_dir = teacher_weights, penalty_dir
        torch.manual_seed(seed)
        self.teacher = make_pdn(out_channels, pdn_size).to(self.device).eval()
        self.student = make_pdn(2 * out_channels, pdn_size).to(self.device)
        self.ae = AutoEncoder(out_channels).to(self.device)
        self.t_mean = torch.zeros(1, out_channels, 1, 1, device=self.device)
        self.t_std = torch.ones(1, out_channels, 1, 1, device=self.device)
        self.norm: dict[str, float] | None = None
        self.log: list[dict] = []

    # ---- teacher -------------------------------------------------------------------------
    def _load_teacher(self) -> None:
        state = torch.load(self.teacher_weights, map_location=self.device, weights_only=True)
        self.teacher.load_state_dict(state)

    def _distill_teacher(self, train: np.ndarray, rng: np.random.Generator) -> None:
        """Approximate teacher pretraining: regress WRN50 layer2+3 features (384 fixed channels)."""
        from defect_inspection.models.patchcore import _wrn50

        net = _wrn50(self.pretrained).eval().to(self.device)
        idx = torch.from_numpy(rng.choice(1536, self.out_ch, replace=False)).to(self.device)

        @torch.no_grad()
        def target(x, hw):
            x1 = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            l2 = net.layer2(net.layer1(x1))
            l3 = F.interpolate(net.layer3(l2), size=l2.shape[-2:], mode="bilinear", align_corners=False)
            f = torch.cat([F.avg_pool2d(l2, 3, 1, 1), F.avg_pool2d(l3, 3, 1, 1)], 1)[:, idx]
            return F.interpolate(f, size=hw, mode="bilinear", align_corners=False)

        opt = torch.optim.Adam(self.teacher.parameters(), lr=self.lr, weight_decay=self.wd)
        self.teacher.train()
        mean = std = None
        for step in range(self.distill_steps):
            x = self._batch(train, rng)
            out = self.teacher(x)
            t = target(x, out.shape[-2:])
            if mean is None:  # fixed per-channel stats from the first batch
                mean, std = t.mean((0, 2, 3), keepdim=True), t.std((0, 2, 3), keepdim=True) + 1e-6
            loss = F.mse_loss(out, (t - mean) / std)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 500 == 0:
                self.log.append({"stage": "distill", "step": step, "loss": float(loss.detach())})
        self.teacher.eval()

    # ---- data ----------------------------------------------------------------------------
    def _batch(self, arr: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        ids = rng.integers(0, len(arr), self.batch_size)
        return torch.from_numpy(arr[ids]).to(self.device)

    def _penalty_batch(self, rng: np.random.Generator) -> torch.Tensor | None:
        if not self.penalty_dir:
            return None
        if not hasattr(self, "_penalty_files"):
            self._penalty_files = sorted(p for p in Path(self.penalty_dir).glob("**/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not self._penalty_files:
                raise FileNotFoundError(f"no images in penalty_dir {self.penalty_dir}")
        from defect_inspection.data.transforms import load_image

        f = self._penalty_files[int(rng.integers(len(self._penalty_files)))]
        return torch.from_numpy(load_image(f, 256, 256)[None]).to(self.device)

    def state_dict(self) -> dict:
        return {
            "teacher": self.teacher.state_dict(), "student": self.student.state_dict(),
            "ae": self.ae.state_dict(), "t_mean": self.t_mean.cpu(), "t_std": self.t_std.cpu(),
            "norm": self.norm, "log": self.log,
        }

    # ---- fit / predict -------------------------------------------------------------------
    def fit(self, images: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n_val = max(1, int(len(images) * self.val_fraction)) if len(images) > 1 else 0
        perm = rng.permutation(len(images))
        val, train = images[perm[:n_val]], images[perm[n_val:]] if n_val else images
        if len(train) == 0:
            train = images

        if self.teacher_weights:
            self._load_teacher()
        else:
            self._distill_teacher(train, rng)
        with torch.no_grad():  # per-channel teacher statistics on training images
            outs = torch.cat([self.teacher(torch.from_numpy(train[i : i + 8]).to(self.device)) for i in range(0, min(len(train), 64), 8)])
            self.t_mean = outs.mean((0, 2, 3), keepdim=True)
            self.t_std = outs.std((0, 2, 3), keepdim=True) + 1e-6

        params = list(self.student.parameters()) + list(self.ae.parameters())
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(0.95 * self.steps)), gamma=0.1)
        self.student.train()
        self.ae.train()
        for step in range(self.steps):
            x = self._batch(train, rng)
            with torch.no_grad():
                t = (self.teacher(x) - self.t_mean) / self.t_std
            s = self.student(x)
            s_st, s_ae = s[:, : self.out_ch], s[:, self.out_ch :]
            d = (t - s_st) ** 2
            q = torch.quantile(d.flatten(), self.hard_q)
            l_st = d[d >= q].mean()  # hard-feature mining
            pen = self._penalty_batch(rng)
            if pen is not None:
                l_st = l_st + (self.student(pen)[:, : self.out_ch] ** 2).mean()
            ae = self.ae(x, t.shape[-2:])
            l_ae = ((t - ae) ** 2).mean()
            l_stae = ((ae.detach() - s_ae) ** 2).mean()
            loss = l_st + l_ae + l_stae
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % 500 == 0 or step == self.steps - 1:
                self.log.append({"stage": "train", "step": step, "loss": float(loss.detach())})
        self.student.eval()
        self.ae.eval()
        self._calibrate(val if n_val else train)

    @torch.no_grad()
    def _raw_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = (self.teacher(x) - self.t_mean) / self.t_std
        s = self.student(x)
        ae = self.ae(x, t.shape[-2:])
        m_st = ((t - s[:, : self.out_ch]) ** 2).mean(1)
        m_ae = ((ae - s[:, self.out_ch :]) ** 2).mean(1)
        return m_st, m_ae

    @torch.no_grad()
    def _calibrate(self, val: np.ndarray) -> None:
        """q_low/q_high quantiles of the two maps on held-out *normal training* images."""
        st, ae = [], []
        for i in range(0, len(val), 8):
            a, b = self._raw_maps(torch.from_numpy(val[i : i + 8]).to(self.device))
            st.append(a.flatten())
            ae.append(b.flatten())
        st, ae = torch.cat(st), torch.cat(ae)
        self.norm = {
            "st_a": float(torch.quantile(st, self.q_low)), "st_b": float(torch.quantile(st, self.q_high)),
            "ae_a": float(torch.quantile(ae, self.q_low)), "ae_b": float(torch.quantile(ae, self.q_high)),
            "n_val_images": len(val),
        }

    @torch.no_grad()
    def predict(self, images: np.ndarray, batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
        assert self.norm is not None, "call fit() first"
        n = self.norm
        H, W = images.shape[-2:]
        maps, scores = [], []
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(images[i : i + batch_size]).to(self.device)
            m_st, m_ae = self._raw_maps(x)
            m = 0.5 * (m_st - n["st_a"]) / max(n["st_b"] - n["st_a"], 1e-8) \
                + 0.5 * (m_ae - n["ae_a"]) / max(n["ae_b"] - n["ae_a"], 1e-8)
            m = F.interpolate(m[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            maps.append(m)
            scores.append(m.reshape(len(m), -1).max(1))
        return np.concatenate(scores), np.concatenate(maps)
