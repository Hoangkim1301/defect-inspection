import numpy as np

from defect_inspection.eval.metrics import image_auroc


def test_perfect_separation():
    assert image_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_inverted():
    assert image_auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_pixel_auroc_and_pro_perfect_and_random():
    from defect_inspection.eval.metrics import pixel_auroc, pro_score

    rng = np.random.default_rng(0)
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[:, 10:16, 10:16] = 1
    perfect = masks.astype(float) + 0.01 * rng.random(masks.shape)
    assert pixel_auroc(masks, perfect) == 1.0
    assert pro_score(masks, perfect) > 0.99
    rand = rng.random(masks.shape)
    assert 0.35 < pixel_auroc(masks, rand) < 0.65
    assert pro_score(masks, rand) < 0.5
