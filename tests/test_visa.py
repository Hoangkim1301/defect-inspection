import numpy as np
import pytest
from PIL import Image

from defect_inspection.data.registry import get_dataset
from defect_inspection.data.visa import list_items


def _write(root, rows):
    (root / "split_csv").mkdir(parents=True)
    lines = ["object,split,label,image,mask"] + [",".join(r) for r in rows]
    (root / "split_csv" / "1cls.csv").write_text("\n".join(lines))
    for r in rows:
        for rel in (r[3], r[4]):
            if rel:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(p)


def test_list_items(tmp_path):
    _write(tmp_path, [
        ("candle", "train", "normal", "candle/Data/Images/Normal/0.JPG", ""),
        ("candle", "test", "normal", "candle/Data/Images/Normal/1.JPG", ""),
        ("candle", "test", "anomaly", "candle/Data/Images/Anomaly/2.JPG", "candle/Data/Masks/Anomaly/2.png"),
        ("pcb1", "test", "normal", "pcb1/Data/Images/Normal/3.JPG", ""),
    ])
    tr = list_items(tmp_path, "candle", "train")
    te = list_items(tmp_path, "candle", "test")
    assert [i.label for i in tr] == [0] and sorted(i.label for i in te) == [0, 1]
    anom = next(i for i in te if i.label == 1)
    norm = next(i for i in te if i.label == 0)
    assert anom.mask is not None and anom.defect_type == "anomaly" and norm.mask is None
    with pytest.raises(FileNotFoundError):
        list_items(tmp_path, "candle", "val")


def test_registry_unknown():
    assert get_dataset("visa") and get_dataset("mvtec_ad")
    with pytest.raises(ValueError):
        get_dataset("nope")
