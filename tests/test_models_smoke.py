import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from defect_inspection.models.registry import build_model


def _images(n=8, size=96):
    return np.random.default_rng(0).normal(size=(n, 3, size, size)).astype(np.float32)


@pytest.mark.parametrize("name,cfg", [
    ("patchcore", {"pretrained": False, "coreset_ratio": 0.05}),
    ("efficientad", {"pretrained": False, "steps": 4, "distill_steps": 3, "val_fraction": 0.25}),
])
def test_fit_predict_shapes(name, cfg):
    x = _images()
    m = build_model(name, cfg, device="cpu", seed=0)
    m.fit(x)
    scores, maps = m.predict(x[:3])
    assert scores.shape == (3,) and maps.shape == (3, 96, 96)
    assert np.isfinite(scores).all() and np.isfinite(maps).all()


def test_unknown_model_and_option():
    with pytest.raises(ValueError):
        build_model("nope", {})
    with pytest.raises(ValueError):
        build_model("patchcore", {"bogus": 1})
