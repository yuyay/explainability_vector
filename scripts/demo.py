"""Predict and explain one image with a classifier equipped with the explainability vector.

Example:
    python scripts/demo.py --image assets/cat.jpg --classnames "cat,dog,bird" --out cat_explained.png
    python scripts/demo.py --image x.jpg --classnames "..." --checkpoint my_finetuned.pt --out x.png

``--checkpoint`` is a CLIP ViT-B/32 image encoder finetuned from the OpenAI weights with a frozen
zero-shot head. Without it, the vector is added to the zero-shot OpenAI CLIP model.
"""
import argparse
import logging
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from xvec import hub  # noqa: E402
from xvec.arithmetic import apply_explainability_vector, load_encoder_state  # noqa: E402
from xvec.model import build_zeroshot_head, load_base, predict_and_explain  # noqa: E402
from xvec.pipeline import VECTOR_FILE  # noqa: E402
from xvec.viz import render_overlay, topk_patches  # noqa: E402

logger = logging.getLogger("demo")


@torch.no_grad()
def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--classnames", required=True, help="comma-separated class names")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--model-source", default=hub.DEFAULT_MODEL_REPO)
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    clip, preprocess = load_base(args.device)
    if args.checkpoint is not None:
        state = load_encoder_state(args.checkpoint)
        clip.visual.load_state_dict({k[len("visual."):]: v for k, v in state.items()})
    vector = load_encoder_state(hub.resolve(args.model_source, VECTOR_FILE))
    visual = apply_explainability_vector(clip.visual, vector, lam=args.lam).eval()

    classnames = [c.strip() for c in args.classnames.split(",") if c.strip()]
    head = build_zeroshot_head(clip, classnames, device=args.device)
    image = preprocess(Image.open(args.image).convert("RGB"))
    logits, attrs = predict_and_explain(visual, head.to(args.device), image[None].to(args.device))
    probs = logits.softmax(dim=1)[0]
    pred = int(probs.argmax())
    patches = topk_patches(attrs[0, :, pred], args.topk)
    logger.info("predicted: %s (p=%.3f); top-%d patches: %s", classnames[pred], probs[pred].item(), args.topk, patches)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    axes[0].imshow(render_overlay(image, range(attrs.size(1))))
    axes[0].set_title("Input")
    axes[1].imshow(render_overlay(image, patches))
    axes[1].set_title(f"{classnames[pred]} (p={probs[pred]:.2f}), top-{args.topk}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    logger.info("saved %s", args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
