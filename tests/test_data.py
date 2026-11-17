import json
import logging

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from xvec.data import Manifest, load_split, make_loader
from xvec.model import load_base

from conftest import TARGETS

_, VAL_PREPROCESS = load_base()


def _fake_release(root, ids, sizes, labels=None):
    gt_dir = root / "gt" / "DTD"
    gt_dir.mkdir(parents=True)
    n = len(ids)
    labels = labels or [0] * n
    save_file({"gt": torch.randn(n, 7, 7), "labels": torch.tensor(labels)}, str(gt_dir / "test.safetensors"))
    with open(gt_dir / "test.jsonl", "w") as f:
        for i, s, y in zip(ids, sizes, labels):
            f.write(json.dumps({"id": i, "label": y, "size": s}) + "\n")
    (gt_dir / "meta.json").write_text(json.dumps({"dataset": "DTD", "attr_dtype": "float32", "channels": 3}))
    return root / "gt"


@pytest.mark.parametrize("ds", ["ImageNet", *TARGETS])
def test_dataset_matches_research(golden, ds):
    if golden.data_root is None:
        pytest.skip("XVEC_DATA_ROOT not set")
    g = golden.load(f"data_{ds}_test_head8")
    d = load_split(ds, "test", golden.data_root, golden.gt_dir, VAL_PREPROCESS)
    for i in range(8):
        img, y, gt = d[i]
        assert torch.equal(img, g["images"][i]), f"{ds}[{i}] image differs"
        assert y == int(g["labels"][i])
        assert torch.equal(gt, g["gt"][i])


def test_manifest_load_shapes(tmp_path):
    gt_root = _fake_release(tmp_path, ["a/x.jpg", "a/y.jpg"], [[224, 224]] * 2, [1, 2])
    m = Manifest.load(gt_root, "DTD", "test")
    assert m.ids == ["a/x.jpg", "a/y.jpg"] and m.labels.tolist() == [1, 2] and m.gt.shape == (2, 7, 7)


def test_load_split_detects_missing_file(tmp_path):
    gt_root = _fake_release(tmp_path, ["a/missing.jpg"], [[224, 224]])
    (tmp_path / "data").mkdir()
    with pytest.raises(ValueError, match="a/missing.jpg"):
        load_split("DTD", "test", tmp_path / "data", gt_root, VAL_PREPROCESS)


def test_load_split_warns_on_size_mismatch(tmp_path, caplog):
    data = tmp_path / "data"
    (data / "a").mkdir(parents=True)
    Image.fromarray(np.zeros((200, 300, 3), dtype=np.uint8)).save(data / "a" / "x.png")
    gt_root = _fake_release(tmp_path, ["a/x.png"], [[224, 224]])
    with caplog.at_level(logging.WARNING):
        d = load_split("DTD", "test", data, gt_root, VAL_PREPROCESS)
    assert "prepare_data.md" in caplog.text
    img, y, gt = d[0]
    assert img.shape == (3, 224, 224) and gt.shape == (1, 7, 7)


def test_make_loader_batches(tmp_path):
    data = tmp_path / "data"
    (data / "a").mkdir(parents=True)
    for n in ("x", "y", "z"):
        Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8)).save(data / "a" / f"{n}.png")
    gt_root = _fake_release(tmp_path, ["a/x.png", "a/y.png", "a/z.png"], [[224, 224]] * 3)
    loader = make_loader(load_split("DTD", "test", data, gt_root, VAL_PREPROCESS), batch_size=2, num_workers=0)
    images, labels, gts = next(iter(loader))
    assert images.shape == (2, 3, 224, 224) and gts.shape == (2, 1, 7, 7)
