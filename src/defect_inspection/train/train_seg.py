"""Training loop for the supervised segmenter. Threshold is chosen on validation, test is evaluated once."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from defect_inspection.data.seg_dataset import get_split, load_items
from defect_inspection.eval.seg_metrics import best_threshold, segmentation_report
from defect_inspection.models.segmenter import build_segmenter


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def predict_probs(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 8) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(x[i : i + batch_size]).to(device)))[:, 0].cpu().numpy()
           for i in range(0, len(x), batch_size)]
    return np.concatenate(out)


def train(cfg: dict, device: str, root: str, out_dir: str, category: str | None = None) -> dict:
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d, t, m = cfg["dataset"], cfg["train"], cfg["model"]
    split = get_split(d["name"], root, seed, category or d.get("category"))
    size, mode = d["image_size"], d.get("resize_mode", "letterbox")
    xtr, mtr = load_items(split["train"], size, mode)
    xva, mva = load_items(split["val"], size, mode)
    xte, mte = load_items(split["test"], size, mode)
    dev = torch.device(device)
    net = build_segmenter(m.get("name", "unet_resnet18"), m.get("pretrained", True)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-4))
    use_amp = bool(t.get("amp", True)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    pos_weight = torch.tensor(float(t.get("pos_weight", 1.0)), device=dev)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(t["epochs"]):
        net.train()
        perm = rng.permutation(len(xtr))
        losses = []
        for i in range(0, len(perm), t["batch_size"]):
            idx = perm[i : i + t["batch_size"]]
            x = torch.from_numpy(xtr[idx]).to(dev)
            y = torch.from_numpy(mtr[idx]).float()[:, None].to(dev)
            if rng.random() < 0.5:  # horizontal flip augmentation
                x, y = x.flip(-1), y.flip(-1)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                logits = net(x)
                loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice_loss(logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        val_probs = predict_probs(net, xva, dev)
        _, val_dice = best_threshold(mva, val_probs)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_dice": val_dice})
        if val_dice > best:
            best, bad = val_dice, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= t.get("patience", 10):
                break
    net.load_state_dict(best_state)
    thr, val_dice = best_threshold(mva, predict_probs(net, xva, dev))
    report = segmentation_report(mte, predict_probs(net, xte, dev), thr)  # test evaluated once, threshold from val
    result = {"val_dice_at_threshold": val_dice, "test": report, "n_train": len(xtr), "n_val": len(xva),
              "n_test": len(xte), "epochs_run": len(history), "seconds": round(time.time() - t0, 1), "history": history}
    torch.save({"state_dict": best_state, "threshold": thr, "cfg": cfg}, out / "best.pt")
    return result
