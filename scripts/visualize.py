"""Draw the qualitative figure of the paper: top-10 patches of each model on three test images.

Example:
    python scripts/visualize.py --data-root /path/to/data --out-dir outputs/figures

Columns: (a) image, (b) GT, (c) zero-shot, (d) finetuned on ImageNet, (e) finetuned on ImageNet+X,
(f) finetuned on target, (g) proposed, (h) finetuned on target+X.
"""
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from xvec import hub  # noqa: E402
from xvec.data import load_split  # noqa: E402
from xvec.metrics import standardize  # noqa: E402
from xvec.model import load_base, predict_and_explain  # noqa: E402
from xvec.pipeline import METHODS, build_visual, load_head  # noqa: E402
from xvec.viz import render_overlay, topk_patches  # noqa: E402

logger = logging.getLogger("visualize")

PAPER_EXAMPLES: List[Tuple[str, int]] = [("Cars", 1900), ("GTSRB", 100), ("RESISC45", 100)]
COLUMNS = ["Image", "GT", "Zero-shot", "FT ImageNet", "FT ImageNet+X", "FT target", "Proposed", "FT target+X"]
@torch.no_grad()
def collect_topk(model_source: Union[str, Path], gt_source: Union[str, Path], data_root: Union[str, Path],
                 device: str = "cpu", k: int = 10, lam: float = 0.7) -> Dict[str, List[int]]:
    """Return ``{"<dataset>:<index>:<gt|method>": top-k patch indices}`` for the paper examples."""
    out: Dict[str, List[int]] = {}
    preprocess = load_base()[1]
    for ds, idx in PAPER_EXAMPLES:
        image, label, gt = load_split(ds, "test", data_root, gt_source, preprocess)[idx]
        out[f"{ds}:{idx}:gt"] = topk_patches(standardize(gt.flatten()[None])[0], k)
        head = load_head(ds, model_source).to(device)
        for method in METHODS:
            visual = build_visual(method, ds, model_source, lam=lam, device=device)
            _, attrs = predict_and_explain(visual, head, image[None].to(device))
            out[f"{ds}:{idx}:{method}"] = topk_patches(attrs[0, :, label], k)
    return out


def draw(model_source, gt_source, data_root, out_dir: Path, device: str, k: int) -> None:
    topk = collect_topk(model_source, gt_source, data_root, device=device, k=k)
    preprocess = load_base()[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds, idx in PAPER_EXAMPLES:
        image = load_split(ds, "test", data_root, gt_source, preprocess)[idx][0]
        fig, axes = plt.subplots(1, len(COLUMNS), figsize=(2 * len(COLUMNS), 2.3))
        panels = [render_overlay(image, range(49))] + [
            render_overlay(image, topk[f"{ds}:{idx}:{key}"]) for key in ["gt", *METHODS]]
        for ax, panel, title in zip(axes, panels, COLUMNS):
            ax.imshow(panel)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        path = out_dir / f"vis_{ds}_{idx:06d}_top{k}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("saved %s", path)


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--model-source", default=hub.DEFAULT_MODEL_REPO)
    ap.add_argument("--gt-source", default=hub.DEFAULT_GT_REPO)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    args = ap.parse_args(argv)
    draw(args.model_source, args.gt_source, args.data_root, args.out_dir, args.device, args.k)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
