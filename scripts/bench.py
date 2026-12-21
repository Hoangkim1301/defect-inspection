"""CPU latency benchmark.

    python scripts/bench.py outputs/onnx/seg/model.onnx outputs/onnx/seg/model_int8.onnx --shape 1 3 256 256 --threads 1 4
"""
import argparse
import json
from pathlib import Path

from defect_inspection.bench.cpu_latency import benchmark, env_info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--shape", type=int, nargs=4, default=[1, 3, 256, 256])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = {"env": env_info(), "results": [benchmark(m, tuple(a.shape), n_runs=a.runs, threads=t) for m in a.models for t in a.threads]}
    lines = ["| model | threads | p50 ms | p95 ms | img/s | size MB |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['threads']} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['throughput_img_s']:.1f} | {r['size_mb']} |" for r in res["results"]]
    print(json.dumps(res["env"]))
    print("\n".join(lines))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
        Path(a.out).with_suffix(".md").write_text(json.dumps(res["env"]) + "\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
