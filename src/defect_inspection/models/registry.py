"""Model name -> instance. Heavy imports (torch) happen inside the builders."""
from __future__ import annotations

from defect_inspection.models.base import AnomalyModel


def build_model(name: str, cfg: dict, device: str = "cpu", seed: int = 0) -> AnomalyModel:
    """`cfg` is the `model:` section of the YAML config (without the `name` key)."""
    cfg = {k: v for k, v in cfg.items() if k != "name"}
    if name == "patchcore":
        from defect_inspection.models.patchcore import PatchCore

        allowed = {"coreset_ratio", "out_dim", "sigma", "pretrained"}
        extra = set(cfg) - allowed - {"backbone", "layers"}
        if extra:
            raise ValueError(f"unknown patchcore options: {sorted(extra)}")
        return PatchCore(device=device, seed=seed, **{k: v for k, v in cfg.items() if k in allowed})
    if name == "efficientad":
        from defect_inspection.models.efficientad import EfficientAD

        return EfficientAD(device=device, seed=seed, **cfg)
    raise ValueError(f"unknown model {name!r}; available: ['efficientad', 'patchcore']")
