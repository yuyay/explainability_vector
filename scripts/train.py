"""Finetune the CLIP ViT-B/32 image encoder with or without explanation supervision.

The zero-shot head stays frozen. The loss is ``(1 - alpha) * MSE(attr[y], std(gt)) + alpha * CE``:
alpha = 1.0 trains a prediction-only classifier (theta_ft, GT unused), and alpha < 1 trains a
self-explaining model (theta_ft*, the paper uses alpha = 0.8).

Examples:
    # theta_ft on a target, from the OpenAI CLIP weights
    python scripts/train.py --dataset Cars --init zeroshot --alpha 1.0 --epochs 35 --out cars_ft.safetensors
    # theta_ft* on ImageNet+X, from theta_ft
    python scripts/train.py --dataset ImageNet --init imagenet_ft.safetensors --alpha 0.8 --epochs 4 \
        --out imagenet_ft_star.safetensors
    # explainability vector = imagenet_ft_star - imagenet_ft
"""
import argparse
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from einops import rearrange
from open_clip_train.scheduler import cosine_lr
from safetensors.torch import save_file
from torch import nn

from xvec import hub
from xvec.arithmetic import load_encoder_state
from xvec.data import load_split, make_loader
from xvec.metrics import standardize
from xvec.model import ZeroShotHead, load_base, predict_and_explain
from xvec.pipeline import load_head

logger = logging.getLogger("train")
LOG_EVERY = 10


def training_step(visual: nn.Module, head: ZeroShotHead,
                  batch: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
                  alpha: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute the training loss of one batch ``(images, labels, gt [B,1,7,7] or None)``."""
    images, labels, gt = batch
    logits, attrs = predict_and_explain(visual, head, images)
    pred_loss = nn.functional.cross_entropy(logits, labels)
    if alpha >= 1.0:
        exp_loss = torch.zeros((), device=logits.device)
    else:
        gt_std = standardize(rearrange(gt.to(attrs.device).squeeze(1), "b h w -> b (h w)"))
        sel = torch.gather(attrs, 2, labels.view(-1, 1, 1).expand(-1, attrs.size(1), 1)).squeeze(2)
        exp_loss = nn.functional.mse_loss(sel, gt_std)
    loss = (1 - alpha) * exp_loss + alpha * pred_loss
    return loss, {"pred": pred_loss.detach(), "exp": exp_loss.detach()}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--init", default="zeroshot", help="'zeroshot' or a checkpoint path")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--gt-source", default=hub.DEFAULT_GT_REPO)
    ap.add_argument("--model-source", default=hub.DEFAULT_MODEL_REPO, help="where to find the zero-shot head")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (for smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    set_seed(args.seed)

    clip, preprocess = load_base()
    visual = clip.visual
    if args.init != "zeroshot":
        state = load_encoder_state(args.init)
        visual.load_state_dict({k[len("visual."):]: v for k, v in state.items()})
    visual = visual.to(args.device).train()
    head = load_head(args.dataset, args.model_source).to(args.device).eval()
    for p in head.parameters():
        p.requires_grad_(False)

    loader = make_loader(load_split(args.dataset, "train", args.data_root, args.gt_source, preprocess),
                         batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    params = [p for p in visual.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scheduler = cosine_lr(optimizer, args.lr, args.warmup, args.epochs * len(loader))

    step = 0
    for epoch in range(args.epochs):
        for i, (images, labels, gt) in enumerate(loader):
            start = time.time()
            scheduler(step)
            optimizer.zero_grad()
            batch = (images.to(args.device), labels.to(args.device), None if args.alpha >= 1.0 else gt)
            loss, parts = training_step(visual, head, batch, args.alpha)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if step % LOG_EVERY == 0:
                logger.info("epoch %d [%d/%d] loss %.5f (pred %.5f, exp %.5f) %.3fs", epoch, i, len(loader),
                            loss.item(), parts["pred"].item(), parts["exp"].item(), time.time() - start)
            step += 1
            if args.max_steps is not None and step >= args.max_steps:
                break
        if args.max_steps is not None and step >= args.max_steps:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = {f"visual.{k}": v.detach().cpu().contiguous() for k, v in visual.state_dict().items()}
    save_file(state, str(args.out))
    logger.info("saved %s", args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
