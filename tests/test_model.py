import json

import pytest
import torch

from xvec.model import ZeroShotHead, build_zeroshot_head, load_base, predict_and_explain


def _build_visual(model_dir, target: str, lam: float):
    from xvec.arithmetic import compose_encoder, load_encoder_state, task_vector

    clip, _ = load_base()
    zs = {k: v for k, v in clip.state_dict().items() if k.startswith("visual.")}
    ft = load_encoder_state(model_dir / f"checkpoints/ViT-B-32/{target}/finetuned.safetensors")
    vec = load_encoder_state(model_dir / "vectors/ViT-B-32/imagenet.safetensors")
    sd = compose_encoder(zs, [(1.0, task_vector(zs, ft)), (lam, vec)])
    clip.visual.load_state_dict({k[len("visual."):]: v for k, v in sd.items()})
    return clip.visual.eval()


def test_predict_and_explain_matches_research(golden):
    pytest.importorskip("xvec.arithmetic")
    g = golden.load("model_cars_batch0")
    visual = _build_visual(golden.model_dir, "Cars", 0.7)
    head = ZeroShotHead.load(golden.model_dir / "heads/ViT-B-32/Cars.safetensors")
    with torch.no_grad():
        logits, attrs = predict_and_explain(visual, head, g["images"])
    assert torch.allclose(logits, g["logits"], atol=1e-4)
    assert torch.allclose(attrs, g["attrs"], atol=1e-4)


def test_build_zeroshot_head_ensembles_open_clip_templates():
    import open_clip

    clip, _ = load_base("cpu")
    templates = open_clip.SIMPLE_IMAGENET_TEMPLATES
    head = build_zeroshot_head(clip, ["cat", "dog"], templates)
    with torch.no_grad():
        emb = clip.encode_text(open_clip.tokenize([t("dog") for t in templates]))
    emb = emb / emb.norm(dim=-1, keepdim=True)
    ref = emb.mean(0) / emb.mean(0).norm() * clip.logit_scale.exp()
    assert head.weight.shape == (2, 512)
    assert torch.allclose(head.weight[1], ref, atol=1e-5)


def test_predict_and_explain_cpu_shapes():
    clip, _ = load_base("cpu")
    head = ZeroShotHead(torch.randn(5, 512))
    with torch.no_grad():
        logits, attrs = predict_and_explain(clip.visual, head, torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 5) and attrs.shape == (2, 49, 5)
    assert torch.allclose(attrs.mean(1), torch.zeros(2, 5), atol=1e-5)


def test_zeroshot_head_roundtrip(tmp_path):
    head = ZeroShotHead(torch.randn(3, 512))
    head.save(tmp_path / "h.safetensors")
    assert torch.equal(ZeroShotHead.load(tmp_path / "h.safetensors").weight, head.weight)
