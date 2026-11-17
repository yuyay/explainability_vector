"""Build the models compared in the paper's main table from the released files."""
import logging
from pathlib import Path
from typing import Union

from torch import nn

from xvec import hub
from xvec.arithmetic import compose_encoder, load_encoder_state, task_vector
from xvec.model import ZeroShotHead, load_base

logger = logging.getLogger(__name__)

BACKBONE = "ViT-B-32"
SOURCE = "ImageNet"
METHODS = ("base", "src_ft", "src_ft_star", "tgt_ft", "proposed", "oracle")
VECTOR_FILE = f"vectors/{BACKBONE}/imagenet.safetensors"


def _ckpt(model_source: Union[str, Path], dataset: str, name: str) -> dict:
    return load_encoder_state(hub.resolve(model_source, f"checkpoints/{BACKBONE}/{dataset}/{name}.safetensors"))


def load_head(dataset: str, model_source: Union[str, Path]) -> ZeroShotHead:
    """Load the released zero-shot head of a dataset."""
    return ZeroShotHead.load(hub.resolve(model_source, f"heads/{BACKBONE}/{dataset}.safetensors"))


def build_visual(method: str, target: str, model_source: Union[str, Path], lam: float = 0.7,
                 device: str = "cpu") -> nn.Module:
    """Return the CLIP vision tower for one table row evaluated on ``target``.

    Methods: ``base`` (theta_base), ``src_ft`` / ``src_ft_star`` (finetuned on ImageNet / ImageNet+X),
    ``tgt_ft`` (finetuned on the target), ``proposed`` (theta_base + tau_ft^T + lam * tau_star^S), and
    ``oracle`` (finetuned on the target with explanation supervision).
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    clip, _ = load_base()
    visual = clip.visual
    if method == "base":
        return visual.to(device).eval()
    if method == "proposed":
        base = {f"visual.{k}": v for k, v in visual.state_dict().items()}
        vector = load_encoder_state(hub.resolve(model_source, VECTOR_FILE))
        state = compose_encoder(base, [(1.0, task_vector(base, _ckpt(model_source, target, "finetuned"))),
                                       (lam, vector)])
    else:
        dataset, name = {"src_ft": (SOURCE, "finetuned"), "src_ft_star": (SOURCE, "finetuned_star"),
                         "tgt_ft": (target, "finetuned"), "oracle": (target, "finetuned_star")}[method]
        state = _ckpt(model_source, dataset, name)
    visual.load_state_dict({k[len("visual."):]: v for k, v in state.items()})
    return visual.to(device).eval()
