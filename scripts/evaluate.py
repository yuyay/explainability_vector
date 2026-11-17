"""Evaluate the six models of the paper's main table on the target datasets.

Example:
    python scripts/evaluate.py --data-root /path/to/data --out outputs/eval.jsonl --device cuda

Each (target, method) pair is appended to --out as one JSON line, so runs can be split across GPUs
with --targets and merged afterwards by scripts/summarize.py.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Union

import torch
from einops import rearrange

from xvec import hub
from xvec.data import load_split, make_loader
from xvec.metrics import Accumulator, standardize
from xvec.model import load_base, predict_and_explain
from xvec.pipeline import METHODS, build_visual, load_head

logger = logging.getLogger("evaluate")
TARGETS = ["Cars", "DTD", "EuroSAT", "GTSRB", "RESISC45", "SUN397", "SVHN", "MNIST", "CIFAR100", "STL10"]


@torch.no_grad()
def evaluate_method(method: str, target: str, model_source: Union[str, Path], gt_source: Union[str, Path],
                    data_root: Union[str, Path], device: str = "cuda", lam: float = 0.7,
                    batch_size: int = 128, num_workers: int = 8) -> Dict[str, float]:
    """Evaluate one table row on the test split of ``target`` and return its metrics."""
    visual = build_visual(method, target, model_source, lam=lam, device=device)
    head = load_head(target, model_source).to(device).eval()
    dataset = load_split(target, "test", data_root, gt_source, load_base()[1])
    acc = Accumulator()
    for images, labels, gt in make_loader(dataset, batch_size=batch_size, num_workers=num_workers):
        images, labels = images.to(device), labels.to(device)
        gt = standardize(rearrange(gt.to(device).squeeze(1), "b h w -> b (h w)"))
        logits, attrs = predict_and_explain(visual, head, images)
        sel = torch.gather(attrs, 2, labels.view(-1, 1, 1).expand(-1, attrs.size(1), 1)).squeeze(2)
        acc.update(logits, labels, sel, gt)
    return acc.compute()


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--model-source", default=hub.DEFAULT_MODEL_REPO)
    ap.add_argument("--gt-source", default=hub.DEFAULT_GT_REPO)
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/eval.jsonl"))
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for target in args.targets.split(","):
        for method in args.methods.split(","):
            metrics = evaluate_method(method, target, args.model_source, args.gt_source, args.data_root,
                                      args.device, args.lam, args.batch_size, args.num_workers)
            row = {"target": target, "method": method, "lam": args.lam, **metrics}
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            logger.info("%s", row)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
