"""Export a trained model to ONNX (+ optional INT8) and check parity.

    python scripts/export.py seg --ckpt outputs/seg/best.pt --out outputs/onnx/seg --size 256
    python scripts/export.py efficientad --state outputs/mvtec_ad/efficientad/bottle_efficientad_state.pt --out outputs/onnx/ead_bottle --size 256
    python scripts/export.py patchcore --state outputs/mvtec_ad/patchcore/bottle_patchcore_state.pt --out outputs/onnx/pc_bottle --size 224
Add --int8 --calib-root DATA --calib-category CAT --calib-n 100 to also write model_int8.onnx (calibration from TRAIN images).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from defect_inspection.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from defect_inspection.export.model_card import build_card, write_model_card
from defect_inspection.export.onnx_export import (
    EfficientADExport,
    PatchCoreBackboneExport,
    SegmenterExport,
    check_parity,
    export_onnx,
)


def load_calibration(a):
    from defect_inspection.data.mvtec import list_items
    from defect_inspection.data.transforms import load_image

    items = list_items(a.calib_root, a.calib_category, "train")[: a.calib_n]
    return np.stack([load_image(i.image, a.size, a.size, a.resize_mode) for i in items])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["seg", "efficientad", "patchcore"])
    ap.add_argument("--ckpt")
    ap.add_argument("--state")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--resize-mode", default="center_crop")
    ap.add_argument("--random-backbone", action="store_true", help="tests only: do not download ImageNet weights")
    ap.add_argument("--name", default=None, help="model name for the card (default: kind + size)")
    ap.add_argument("--dataset-name", default="unspecified")
    ap.add_argument("--license-note", default="unspecified (check the dataset licence)")
    ap.add_argument("--image-size", type=int, default=None, help="short-side resize for center_crop models")
    ap.add_argument("--threshold-json", default=None, help="<cat>_threshold.json from run_model with threshold.holdout_fraction")
    ap.add_argument("--results-json", default=None, help="results.json from run_model")
    ap.add_argument("--category", default=None, help="key in results.json")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-root")
    ap.add_argument("--calib-category", default="bottle")
    ap.add_argument("--calib-n", type=int, default=100)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, a.size, a.size)
    names = ("image",), ("output",)
    if a.kind == "seg":
        from defect_inspection.models.segmenter import build_segmenter

        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)  # own checkpoint (trusted)
        net = build_segmenter(ck["cfg"]["model"].get("name", "unet_resnet18"), pretrained=False)
        net.load_state_dict(ck["state_dict"])
        mod, extra = SegmenterExport(net), {"threshold": ck["threshold"]}
    elif a.kind == "efficientad":
        from defect_inspection.models.efficientad import EfficientAD

        st = torch.load(a.state, map_location="cpu", weights_only=False)  # own state file (trusted)
        m = EfficientAD(device="cpu", steps=0)
        m.teacher.load_state_dict(st["teacher"]); m.student.load_state_dict(st["student"]); m.ae.load_state_dict(st["ae"])
        m.t_mean, m.t_std, m.norm = st["t_mean"], st["t_std"], st["norm"]
        mod, extra, names = EfficientADExport(m), {"norm": m.norm}, (("image",), ("anomaly_map", "score"))
    else:
        from defect_inspection.models.patchcore import PatchCore

        st = torch.load(a.state, map_location="cpu", weights_only=False)
        m = PatchCore(device="cpu", pretrained=not a.random_backbone)  # backbone = ImageNet weights, same as training
        np.save(out / "bank.npy", st["bank"].numpy())
        mod, extra, names = PatchCoreBackboneExport(m), {"bank": "bank.npy"}, (("image",), ("features",))
    onnx_path = out / "model.onnx"
    export_onnx(mod, example, onnx_path, names[0], names[1], opset=a.opset)
    samples = np.random.default_rng(0).normal(size=(2, 3, a.size, a.size)).astype(np.float32)
    report = {"parity": check_parity(lambda t: mod(t), onnx_path, samples), "opset": a.opset, "extra": extra}
    if a.int8:
        from defect_inspection.export.quantize import quantize_static_int8

        quantize_static_int8(onnx_path, out / "model_int8.onnx", load_calibration(a))
        report["int8"] = {"file": "model_int8.onnx", "calib_images": a.calib_n, "calib_source": f"{a.calib_category}/train"}
    thr = json.loads(Path(a.threshold_json).read_text()) if a.threshold_json else None
    metrics = {}
    if a.results_json and a.category:
        metrics = {k: v for k, v in json.loads(Path(a.results_json).read_text())[a.category].items() if k != "seconds"}
    algo = {"seg": "U-Net (ResNet18 encoder)", "efficientad": "EfficientAD-style student-teacher (re-implementation)",
            "patchcore": "PatchCore (WideResNet50, coreset)"}[a.kind]
    outputs = {"seg": {"probability_map": {"shape": [1, a.size, a.size]}},
               "efficientad": {"anomaly_map": {"shape": [1, a.size, a.size]}, "score": {"shape": [1]}},
               "patchcore": {"features": {"shape": [1, "h*w", 1024]}}}[a.kind]
    card = build_card(
        name=a.name or f"{a.kind}_{a.size}", kind=a.kind, algorithm=algo, dataset_name=a.dataset_name,
        license_note=a.license_note, size=(a.size, a.size), resize_mode=a.resize_mode, image_size=a.image_size,
        mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist(), opset=a.opset, outputs=outputs,
        bank_file="bank.npy" if a.kind == "patchcore" else None, threshold=thr, metrics=metrics,
        limitations=["Single training run; see the repository README for evaluation protocol and caveats."])
    if a.int8:
        card["defect_inspection"]["onnx"]["int8_file"] = "model_int8.onnx"
    write_model_card(out / "model_card.md", card)
    (out / "export_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
