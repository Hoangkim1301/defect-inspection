import subprocess
import sys
from pathlib import Path

import numpy as np


def test_eval_from_maps_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    masks = np.zeros((6, 16, 16), np.uint8)
    masks[:3, 4:8, 4:8] = 1
    maps = masks + 0.05 * rng.random(masks.shape)
    labels = np.array([1, 1, 1, 0, 0, 0])
    np.savez_compressed(tmp_path / "toy_maps.npz", maps=maps.astype(np.float32), masks=masks,
                        labels=labels, scores=maps.reshape(6, -1).max(1))
    script = Path(__file__).parents[1] / "scripts" / "eval_from_maps.py"
    out = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True, text=True, check=False,
                         env={"PYTHONPATH": str(Path(__file__).parents[1] / "src")})
    assert out.returncode == 0, out.stderr
    assert "toy" in out.stdout and "1.000" in out.stdout
