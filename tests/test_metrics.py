import math

import pytest
import torch

from xvec.metrics import Accumulator, iou_at_k, kendall, standardize


def test_iou_at_k_known():
    pred = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    gt = torch.tensor([[3.0, 0.0, 2.0, 1.0]])
    assert iou_at_k(pred, gt, 1).item() == 1.0
    assert iou_at_k(pred, gt, 2).item() == pytest.approx(1 / 3)


def test_kendall_perfect_and_reversed():
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    assert kendall(x, x).item() == pytest.approx(1.0)
    assert kendall(x, x.flip(1)).item() == pytest.approx(-1.0)


def test_standardize_matches_original_eps():
    g = torch.tensor([[1.0, 2.0, 3.0]])
    expected = (g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-6)
    assert torch.equal(standardize(g), expected)


def test_e_rmse_is_sqrt_of_batch_mean_mse():
    acc = Accumulator()
    logits = torch.tensor([[1.0, 0.0]])
    acc.update(logits, torch.tensor([0]), torch.zeros(1, 49), torch.ones(1, 49))        # MSE 1
    acc.update(logits, torch.tensor([1]), torch.zeros(1, 49), torch.full((1, 49), 2.0))  # MSE 4
    out = acc.compute()
    assert out["e_rmse"] == pytest.approx(math.sqrt(2.5))
    assert out["top1"] == pytest.approx(0.5)
    assert out["n"] == 2


@pytest.mark.slow
def test_evaluate_dtd_proposed_matches_research(golden):
    from scripts.evaluate import evaluate_method

    if golden.data_root is None:
        pytest.skip("XVEC_DATA_ROOT not set")
    ref = golden.load_json("metrics_dtd_proposed")
    out = evaluate_method("proposed", "DTD", golden.model_dir, golden.gt_dir, golden.data_root,
                          device="cuda", lam=0.7, batch_size=128)
    for k in ["top1", "e_rmse", "kendall", "iou@1", "iou@5", "iou@10"]:
        assert out[k] == pytest.approx(ref[k], abs=1e-6), k
