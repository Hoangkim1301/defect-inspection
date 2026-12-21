"""Train the supervised segmenter.

    python scripts/train_seg.py configs/seg_mvtec_supervised.yaml --root /content/mvtec_ad --category bottle --out outputs/seg/bottle
"""
import argparse
import json
from pathlib import Path

import yaml

from defect_inspection.train.train_seg import train


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--root", required=True)
    ap.add_argument("--category", default=None, help="for mvtec_supervised")
    ap.add_argument("--out", default="outputs/seg")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    res = train(cfg, a.device, a.root, a.out, a.category)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
