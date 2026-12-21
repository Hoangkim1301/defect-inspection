import numpy as np

from defect_inspection.eval.metrics import pro_score, pro_score_hist


def _toy(seed=0, n=6, noise=0.5):
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, 32, 32), np.uint8)
    masks[: n // 2, 4:10, 4:10] = 1
    masks[: n // 2, 20:24, 20:28] = 1  # second region in the same images
    maps = masks * 1.0 + noise * rng.random(masks.shape)
    return masks, maps


def test_hist_matches_own_on_toy():
    masks, maps = _toy()
    a, b = pro_score(masks, maps, n_thresholds=1000), pro_score_hist(masks, maps, n_bins=5000)
    assert abs(a - b) < 0.01


def test_hist_perfect_and_random():
    masks, maps = _toy(noise=0.01)
    assert pro_score_hist(masks, maps) > 0.99
    rng = np.random.default_rng(1)
    assert pro_score_hist(masks, rng.random(masks.shape)) < 0.3 + 0.1  # random ~ fpr_limit/2 area


def test_known_answer_single_pixel_region():
    # one 1-pixel region with score 1.0; normal pixels 0.0 except none above: PRO=1 at FPR=0
    masks = np.zeros((1, 4, 4), np.uint8)
    masks[0, 1, 1] = 1
    maps = masks.astype(float)
    assert pro_score_hist(masks, maps, n_bins=100) > 0.99
