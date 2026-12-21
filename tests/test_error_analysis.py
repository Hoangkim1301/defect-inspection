import numpy as np

from defect_inspection.eval.error_analysis import analyse_category, to_markdown


def test_analyse_toy():
    rng = np.random.default_rng(0)
    masks = np.zeros((8, 16, 16), np.uint8)
    masks[:4, 3:8, 3:8] = 1
    maps = masks + 0.1 * rng.random(masks.shape)
    d = {
        "maps": maps, "masks": masks, "labels": np.array([1] * 4 + [0] * 4),
        "scores": maps.reshape(8, -1).max(1),
        "defect_types": np.array(["crack", "crack", "hole", "hole", "good", "good", "good", "good"]),
        "files": np.array([f"{i}.png" for i in range(8)]),
    }
    r = analyse_category(d, k=2)
    assert set(r["by_type"]) == {"crack", "hole"}
    assert r["by_type"]["crack"]["image_auroc_vs_normal"] == 1.0
    assert len(r["lowest_scored_anomalous"]) == 2
    assert "crack" in to_markdown({"toy": r})
