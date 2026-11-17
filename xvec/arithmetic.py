"""Task arithmetic on CLIP vision-tower state dicts.

All state dicts handled here use open_clip keys of the vision tower, e.g. ``visual.conv1.weight``.
"""
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch
from safetensors.torch import load_file
from torch import nn

logger = logging.getLogger(__name__)

StateDict = Dict[str, torch.Tensor]
_SKIP_DTYPES = (torch.int64, torch.uint8)
_ANCHOR = "visual.conv1.weight"


def load_encoder_state(path: Union[str, Path], trust_pickle: bool = False) -> StateDict:
    """Load a vision-tower state dict from ``.safetensors`` or ``.pt`` and normalize its keys.

    Accepted key styles: ``model.visual.*`` (task vectors ``ImageEncoder``), ``visual.*`` (open_clip
    ``CLIP``), and bare vision-tower keys such as ``conv1.weight`` (``CLIP.visual``). A ``module.``
    prefix (multi-GPU wrappers) and an outer ``{"state_dict": ...}`` or ``{"model": ...}`` are removed.
    Non-visual keys are dropped.

    Args:
        path: Checkpoint file.
        trust_pickle: Allow ``.pt`` files that pickle a whole module (e.g. task vectors saves the
            ``ImageEncoder`` with ``torch.save(model)``). Only use it for files you trust.

    Raises:
        KeyError: If the file contains no vision-tower weights.
        ValueError: If a pickled module is found and ``trust_pickle`` is False.
    """
    path = Path(path)
    if path.suffix == ".safetensors":
        raw = load_file(str(path))
    else:
        try:
            raw = torch.load(path, map_location="cpu", weights_only=not trust_pickle)
        except pickle.UnpicklingError as e:
            raise ValueError(f"{path} pickles Python objects (e.g. a whole module). Re-save it with "
                             "torch.save(model.state_dict(), ...) or pass trust_pickle=True if you "
                             "trust the file.") from e
        if isinstance(raw, nn.Module):
            raw = raw.state_dict()
        for wrapper in ("state_dict", "model"):
            if isinstance(raw, dict) and isinstance(raw.get(wrapper), dict):
                raw = raw[wrapper]
    raw = {k[len("module."):] if k.startswith("module.") else k: v for k, v in raw.items()}
    if any(k.startswith(("model.visual.", "visual.")) for k in raw):
        out = {}
        for k, v in raw.items():
            if k.startswith("model.visual."):
                out[k[len("model."):]] = v
            elif k.startswith("visual."):
                out[k] = v
    elif "conv1.weight" in raw:
        # Bare CLIP.visual keys (its own ``transformer.*`` included); no text-tower keys can be here.
        out = {f"visual.{k}": v for k, v in raw.items()}
    else:
        out = {}
    if _ANCHOR not in out:
        raise KeyError(f"{path} contains no CLIP vision-tower weights (missing {_ANCHOR})")
    return out


def task_vector(pretrained: StateDict, finetuned: StateDict) -> StateDict:
    """Return ``finetuned - pretrained`` (integer buffers skipped).

    Raises:
        KeyError: If the two state dicts do not have the same keys.
    """
    if set(pretrained) != set(finetuned):
        diff = sorted(set(pretrained) ^ set(finetuned))
        raise KeyError(f"state dicts have different keys, e.g. {diff[:3]}")
    return {k: finetuned[k] - pretrained[k] for k in finetuned if pretrained[k].dtype not in _SKIP_DTYPES}


def compose_encoder(base: StateDict, deltas: List[Tuple[float, StateDict]]) -> StateDict:
    """Return ``base + (sum_i coef_i * delta_i)``.

    The scaled deltas are summed first and then added to ``base``. This order matches the original
    implementation and keeps the results bit-exact.

    Raises:
        KeyError: If a delta has keys that are not in ``base``.
    """
    for _, delta in deltas:
        unknown = [k for k in delta if k not in base]
        if unknown:
            raise KeyError(f"delta keys not found in base: {unknown[:3]}")
    out = {}
    for k, v in base.items():
        total = None
        for coef, delta in deltas:
            if k in delta:
                term = coef * delta[k].to(v.device)
                total = term if total is None else total + term
        out[k] = v if total is None else v + total
    return out


@torch.no_grad()
def apply_explainability_vector(visual: nn.Module, vector: StateDict, lam: float = 0.7) -> nn.Module:
    """Add ``lam * vector`` to a CLIP vision tower in place and return it.

    Args:
        visual: ``clip_model.visual`` of a classifier finetuned from OpenAI CLIP ViT-B/32 with a frozen
            zero-shot head.
        vector: Explainability vector with ``visual.*`` keys.
        lam: Scaling coefficient lambda_2 (0.7 in the paper).
    """
    state = visual.state_dict()
    missing = [k for k in vector if k[len("visual."):] not in state]
    if missing:
        raise KeyError(f"vector keys not found in the vision tower: {missing[:3]}")
    for k, v in vector.items():
        param = state[k[len("visual."):]]
        param.add_(lam * v.to(param.device, param.dtype))
    return visual
