"""Compare the C++ example with Python ONNX Runtime on the same inputs.

    python scripts/compare_cpp.py --binary build/ort_infer --model outputs/onnx/seg_bottle/model.onnx --kind seg --size 256 \
        [--image some.png --mode letterbox --image-size 256]

1) raw-tensor test: random CHW float32 tensor -> both runtimes (tests the inference path, should match closely);
2) optional image test: Python preprocessing (Pillow) vs C++ preprocessing (plain bilinear): reports the score difference.
"""
import argparse
import json
import subprocess
import tempfile

import numpy as np
from PIL import Image

from defect_inspection.data.transforms import preprocess_image
from defect_inspection.export.onnx_export import run_onnx


def cpp_score(binary, model, inp, kind, size, extra=()):
    r = subprocess.run([binary, model, inp, kind, str(size), *extra], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return float(r.stdout.split()[1])


def py_score(model, x, kind):
    outs = run_onnx(model, x[None].astype(np.float32))
    return float(outs[1][0]) if kind == "efficientad" and len(outs) > 1 else float(outs[0].max())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["efficientad", "seg"], required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--image", default=None)
    ap.add_argument("--mode", default="center_crop")
    ap.add_argument("--image-size", type=int, default=None)
    a = ap.parse_args(argv)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        x = np.random.default_rng(0).normal(size=(3, a.size, a.size)).astype(np.float32)
        x.tofile(f"{td}/x.bin")
        c, p = cpp_score(a.binary, a.model, f"{td}/x.bin", a.kind, a.size), py_score(a.model, x, a.kind)
        res["raw_tensor"] = {"cpp": c, "python": p, "abs_diff": abs(c - p)}
        if a.image:
            im = Image.open(a.image).convert("RGB")
            im.save(f"{td}/in.ppm")
            xp, _ = preprocess_image(im, a.image_size or a.size, a.size, a.mode)
            extra = ["--mode", a.mode, "--image-size", str(a.image_size or a.size)]
            c, p = cpp_score(a.binary, a.model, f"{td}/in.ppm", a.kind, a.size, extra), py_score(a.model, xp, a.kind)
            res["image"] = {"cpp": c, "python": p, "abs_diff": abs(c - p), "note": "different resize implementations"}
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
