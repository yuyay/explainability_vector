import numpy as np
import pytest
import torch

from scripts.visualize import PAPER_EXAMPLES, collect_topk, render_overlay, topk_patches


def test_topk_patches_returns_sorted_indices():
    a = torch.zeros(49)
    a[[3, 40, 7]] = torch.tensor([3.0, 2.0, 1.0])
    assert topk_patches(a, k=2) == [3, 40]


def test_render_overlay_dims_non_selected_patches():
    img = torch.ones(3, 224, 224)
    out = render_overlay(img, [0], patch_size=32)
    assert out.shape == (224, 224, 3)
    assert out[:32, :32].mean() > out[32:64, 32:64].mean()


def test_paper_examples():
    assert PAPER_EXAMPLES == [("Cars", 1900), ("GTSRB", 100), ("RESISC45", 100)]


@pytest.mark.slow
def test_visualize_topk_matches_research(golden):
    if golden.data_root is None:
        pytest.skip("XVEC_DATA_ROOT not set")
    got = collect_topk(golden.model_dir, golden.gt_dir, golden.data_root, device="cpu")
    assert got == golden.load_json("vis_topk")
