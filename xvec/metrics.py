"""Classification and explanation metrics: top-1, E-RMSE, Kendall rank correlation, IoU@k.

Accumulation follows the original implementation so that values match exactly: E-RMSE is the square
root of the mean of per-batch MSEs, and the other explanation scores are averaged over samples.
"""
import math
from collections import defaultdict
from typing import Dict, Tuple

import torch
from torchmetrics.regression import KendallRankCorrCoef

IOU_KS: Tuple[int, ...] = (1, 5, 10)


def standardize(attrs: torch.Tensor) -> torch.Tensor:
    """Standardize GT attributions per sample over patches: ``(g - mean) / (std + 1e-6)``."""
    return (attrs - attrs.mean(dim=1, keepdim=True)) / (attrs.std(dim=1, keepdim=True) + 1e-6)


def kendall(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-sample Kendall rank correlation between [B, N] attribution maps."""
    metric = KendallRankCorrCoef()
    return torch.stack([metric(pred[i], gt[i]) for i in range(pred.size(0))], dim=0)


def iou_at_k(pred: torch.Tensor, gt: torch.Tensor, k: int) -> torch.Tensor:
    """Per-sample IoU between the index sets of the top-k predicted and top-k GT patches."""
    pred_top = torch.topk(pred, k, dim=-1).indices.tolist()
    gt_top = torch.topk(gt, k, dim=-1).indices.tolist()
    scores = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(pred_top, gt_top)]
    return torch.tensor(scores, device=pred.device)


class Accumulator:
    """Accumulates metrics over evaluation batches."""

    def __init__(self) -> None:
        self.correct = 0.0
        self.n = 0
        self.mse_sum = 0.0
        self.batches = 0
        self.sums: Dict[str, float] = defaultdict(float)

    def update(self, logits: torch.Tensor, labels: torch.Tensor, sel_attrs: torch.Tensor,
               gt_std: torch.Tensor) -> None:
        """Add one batch.

        Args:
            logits: [B, C] class logits.
            labels: [B] ground-truth labels.
            sel_attrs: [B, N] predicted attributions of the ground-truth class.
            gt_std: [B, N] standardized GT attributions.
        """
        pred = logits.argmax(dim=1, keepdim=True)
        self.correct += pred.eq(labels.view_as(pred)).sum().item()
        self.mse_sum += torch.nn.functional.mse_loss(sel_attrs, gt_std).item()
        self.sums["kendall"] += kendall(sel_attrs, gt_std).sum().item()
        for k in IOU_KS:
            self.sums[f"iou@{k}"] += iou_at_k(sel_attrs, gt_std, k).sum().item()
        self.n += labels.size(0)
        self.batches += 1

    def compute(self) -> Dict[str, float]:
        out = {"top1": self.correct / self.n, "e_rmse": math.sqrt(self.mse_sum / self.batches), "n": self.n}
        out.update({k: v / self.n for k, v in self.sums.items()})
        return out
