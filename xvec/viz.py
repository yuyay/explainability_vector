"""Helpers to show patch-level explanations on images."""
from typing import List, Sequence

import numpy as np
import torch

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
DIM = 0.3


def topk_patches(attrs: torch.Tensor, k: int = 10) -> List[int]:
    """Indices of the k largest patch attributions, sorted ascending."""
    return sorted(torch.topk(attrs.flatten(), k).indices.tolist())


def render_overlay(image: torch.Tensor, patches: Sequence[int], patch_size: int = 32) -> np.ndarray:
    """Return an HxWx3 float image in [0, 1] where patches outside ``patches`` are dimmed.

    Args:
        image: CLIP-normalized image tensor [3, H, W].
        patches: Row-major indices of the patches to keep bright.
        patch_size: Patch size in pixels (32 for ViT-B/32).
    """
    img = (image.cpu() * CLIP_STD + CLIP_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    grid = img.shape[0] // patch_size
    mask = np.full((grid, grid), DIM, dtype=img.dtype)
    for p in patches:
        mask[p // grid, p % grid] = 1.0
    mask = np.kron(mask, np.ones((patch_size, patch_size), dtype=img.dtype))
    return img * mask[..., None]
