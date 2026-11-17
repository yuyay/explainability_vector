"""xvec: explainability vectors for CLIP ViT-B/32 classifiers."""
from xvec.arithmetic import apply_explainability_vector, compose_encoder, load_encoder_state, task_vector
from xvec.model import ZeroShotHead, build_zeroshot_head, load_base, predict_and_explain
from xvec.viz import render_overlay, topk_patches

__all__ = [
    "ZeroShotHead",
    "apply_explainability_vector",
    "build_zeroshot_head",
    "compose_encoder",
    "load_base",
    "load_encoder_state",
    "predict_and_explain",
    "render_overlay",
    "task_vector",
    "topk_patches",
]
