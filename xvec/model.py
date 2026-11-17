"""Self-explaining CLIP ViT: one forward pass yields class logits and patch-level attributions.

The explanation is produced by applying the (frozen) zero-shot classification head, built from
class-name text embeddings, to every projected patch token in addition to the pooled image token.
"""
import logging
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import open_clip
import torch
from safetensors.torch import load_file, save_file
from torch import nn

logger = logging.getLogger(__name__)

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"


def load_base(device: str = "cpu") -> Tuple[open_clip.CLIP, Callable]:
    """Load the OpenAI CLIP ViT-B/32 base model (theta_base) and its evaluation preprocessing."""
    model, _, val_preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    return model.to(device).eval(), val_preprocess


class ZeroShotHead(nn.Linear):
    """Linear head on L2-normalized image features; weights are scaled class text embeddings."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        num_classes, dim = weight.shape
        super().__init__(dim, num_classes)
        self.weight = nn.Parameter(weight.detach().clone().float())
        self.bias = nn.Parameter(torch.zeros(num_classes) if bias is None else bias.detach().clone().float())

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return super().forward(feats)

    def save(self, path: Union[str, Path]) -> None:
        save_file({"weight": self.weight.detach().contiguous(), "bias": self.bias.detach().contiguous()}, str(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ZeroShotHead":
        sd = load_file(str(path))
        return cls(sd["weight"], sd.get("bias"))


@torch.no_grad()
def build_zeroshot_head(
    clip_model: open_clip.CLIP,
    classnames: List[str],
    templates: Optional[List[Callable[[str], str]]] = None,
    device: str = "cpu",
) -> ZeroShotHead:
    """Build a zero-shot head from class names by CLIP prompt ensembling.

    For each class, every template is embedded and normalized, the embeddings are averaged and
    re-normalized, and the result is scaled by the CLIP logit scale. The default is the single template
    "a photo of a {c}."; open_clip provides larger sets such as ``open_clip.OPENAI_IMAGENET_TEMPLATES``.
    """
    if templates is None:
        templates = [lambda c: f"a photo of a {c}."]
    clip_model = clip_model.to(device).eval()
    context_length = getattr(clip_model, "context_length", 77)
    weights = []
    for name in classnames:
        tokens = open_clip.tokenize([t(name) for t in templates], context_length=context_length).to(device)
        emb = clip_model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.mean(dim=0)
        weights.append(emb / emb.norm())
    weight = torch.stack(weights, dim=0) * clip_model.logit_scale.exp()
    return ZeroShotHead(weight.float().cpu())


def predict_and_explain(
    visual: nn.Module,
    head: ZeroShotHead,
    images: torch.Tensor,
    normalize: str = "each_class",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return class logits [B, C] and patch attributions [B, num_patches, C] in one forward pass.

    Args:
        visual: The CLIP vision tower (``clip_model.visual``), possibly edited by task arithmetic.
        head: Zero-shot classification head.
        images: Preprocessed images [B, 3, 224, 224].
        normalize: ``"each_class"`` standardizes attributions over patches for each class;
            ``"none"`` returns raw patch logits.
    """
    if normalize not in ("each_class", "none"):
        raise ValueError(f"Unknown normalize mode: {normalize}")
    original = visual.output_tokens
    visual.output_tokens = True
    try:
        image_feats, patch_feats = visual(images)
    finally:
        visual.output_tokens = original
    if getattr(visual, "proj", None) is not None:
        patch_feats = patch_feats @ visual.proj
    logits = head(image_feats)
    attrs = head(patch_feats)
    if normalize == "each_class":
        attrs = (attrs - attrs.mean(dim=1, keepdim=True)) / attrs.std(dim=1, keepdim=True)
    return logits, attrs
