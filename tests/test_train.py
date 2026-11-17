import json

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from scripts.train import cosine_lr, main, training_step
from xvec.arithmetic import load_encoder_state
from xvec.pipeline import build_visual, load_head


def test_training_step_loss_matches_research(golden):
    g = golden.load("train_step_imagenet")
    visual = build_visual("src_ft", "ImageNet", golden.model_dir)
    head = load_head("ImageNet", golden.model_dir)
    with torch.no_grad():
        loss, parts = training_step(visual, head, (g["images"], g["labels"], g["gt"]), alpha=0.8)
    assert parts["pred"].item() == pytest.approx(g["pred_loss"], abs=1e-5)
    assert parts["exp"].item() == pytest.approx(g["exp_loss"], abs=1e-5)
    assert loss.item() == pytest.approx(g["loss"], abs=1e-5)


def test_alpha_one_ignores_gt(model_dir):
    visual = build_visual("base", "DTD", model_dir)
    head = load_head("DTD", model_dir)
    loss, parts = training_step(visual, head, (torch.randn(2, 3, 224, 224), torch.tensor([0, 1]), None), alpha=1.0)
    assert torch.isfinite(loss) and parts["exp"].item() == 0.0


def test_cosine_lr_warmup_then_decay():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = cosine_lr(opt, 1.0, warmup_length=2, steps=10)
    sched(0)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.5)
    sched(2)
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0)
    sched(9)
    assert opt.param_groups[0]["lr"] < 0.1


def test_train_cli_smoke(tmp_path, model_dir):
    data = tmp_path / "data" / "a"
    data.mkdir(parents=True)
    ids = []
    for i in range(4):
        Image.fromarray(np.full((224, 224, 3), 40 * i, dtype=np.uint8)).save(data / f"{i}.png")
        ids.append(f"a/{i}.png")
    gt_dir = tmp_path / "gt" / "DTD"
    gt_dir.mkdir(parents=True)
    save_file({"gt": torch.randn(4, 7, 7), "labels": torch.tensor([0, 1, 2, 3])}, str(gt_dir / "train.safetensors"))
    with open(gt_dir / "train.jsonl", "w") as f:
        for i, sid in enumerate(ids):
            f.write(json.dumps({"id": sid, "label": i, "size": [224, 224]}) + "\n")
    (gt_dir / "meta.json").write_text(json.dumps({"dataset": "DTD", "attr_dtype": "float32", "channels": 3}))
    out = tmp_path / "out.safetensors"
    main(["--dataset", "DTD", "--init", "zeroshot", "--alpha", "0.8", "--epochs", "1", "--batch-size", "2",
          "--max-steps", "1", "--num-workers", "0", "--device", "cpu", "--data-root", str(tmp_path / "data"),
          "--gt-source", str(tmp_path / "gt"), "--model-source", str(model_dir), "--out", str(out)])
    assert "visual.conv1.weight" in load_encoder_state(out)
