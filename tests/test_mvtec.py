import numpy as np
from PIL import Image

from defect_inspection.data.mvtec import list_items, load_image, load_mask


def _img(p, v=128, size=(40, 30)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), v, np.uint8)).save(p)


def test_list_and_load(tmp_path):
    r = tmp_path / "bottle"
    _img(r / "train/good/000.png")
    _img(r / "test/good/000.png")
    _img(r / "test/broken/000.png")
    m = np.zeros((30, 40), np.uint8)
    m[5:10, 5:10] = 255
    (r / "ground_truth/broken").mkdir(parents=True)
    Image.fromarray(m).save(r / "ground_truth/broken/000_mask.png")
    items = list_items(tmp_path, "bottle", "test")
    assert [i.label for i in items] == [1, 0]  # 'broken' sorts before 'good'
    x = load_image(items[0].image, 32, 24)
    assert x.shape == (3, 24, 24) and x.dtype == np.float32
    mk = load_mask(items[0].mask, 32, 24, None)
    assert mk.shape == (24, 24) and mk.sum() > 0
    assert load_mask(None, 32, 24, None).sum() == 0
