import pytest
import torch

from xvec import hub
from xvec.arithmetic import apply_explainability_vector, compose_encoder, load_encoder_state, task_vector
from xvec.model import load_base


def test_load_encoder_state_accepts_task_vectors_format(tmp_path):
    torch.save({"model.visual.conv1.weight": torch.ones(2), "model.token_embedding.weight": torch.ones(1)},
               tmp_path / "a.pt")
    assert set(load_encoder_state(tmp_path / "a.pt")) == {"visual.conv1.weight"}


def test_load_encoder_state_accepts_open_clip_formats(tmp_path):
    torch.save({"conv1.weight": torch.ones(2)}, tmp_path / "b.pt")
    torch.save({"visual.conv1.weight": torch.ones(2), "logit_scale": torch.ones(())}, tmp_path / "c.pt")
    assert set(load_encoder_state(tmp_path / "b.pt")) == {"visual.conv1.weight"}
    assert set(load_encoder_state(tmp_path / "c.pt")) == {"visual.conv1.weight"}


def test_load_encoder_state_rejects_non_visual(tmp_path):
    torch.save({"model.token_embedding.weight": torch.ones(1)}, tmp_path / "d.pt")
    with pytest.raises(KeyError):
        load_encoder_state(tmp_path / "d.pt")


def test_compose_sums_deltas_before_adding_base():
    base = {"w": torch.tensor([1.0])}
    d1, d2 = {"w": torch.tensor([1e-8])}, {"w": torch.tensor([1e-8])}
    out = compose_encoder(base, [(1.0, d1), (1.0, d2)])
    assert torch.equal(out["w"], base["w"] + (d1["w"] + d2["w"]))


def test_compose_matches_research_proposed(golden):
    clip, _ = load_base()
    zs = {k: v for k, v in clip.state_dict().items() if k.startswith("visual.")}
    ft = load_encoder_state(golden.model_dir / "checkpoints/ViT-B-32/Cars/finetuned.safetensors")
    vec = load_encoder_state(golden.model_dir / "vectors/ViT-B-32/imagenet.safetensors")
    out = compose_encoder(zs, [(1.0, task_vector(zs, ft)), (0.7, vec)])
    for k, v in golden.load("encoder_cars_proposed").items():
        assert torch.equal(out[k], v), k


def test_apply_explainability_vector_adds_scaled_vector():
    clip, _ = load_base()
    before = clip.visual.conv1.weight.detach().clone()
    vec = {"visual.conv1.weight": torch.ones_like(before)}
    apply_explainability_vector(clip.visual, vec, lam=0.5)
    assert torch.allclose(clip.visual.conv1.weight, before + 0.5)


def test_hub_resolve_local_dir(tmp_path):
    (tmp_path / "x.txt").write_text("1")
    assert hub.resolve(tmp_path, "x.txt") == tmp_path / "x.txt"


def test_hub_resolve_local_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        hub.resolve(tmp_path, "missing.txt")


def test_load_encoder_state_round_trips_bare_clip_visual(tmp_path):
    clip, _ = load_base()
    torch.save(clip.visual.state_dict(), tmp_path / "bare.pt")
    state = load_encoder_state(tmp_path / "bare.pt")
    assert len(state) == len(clip.visual.state_dict())
    clip.visual.load_state_dict({k[len("visual."):]: v for k, v in state.items()})


def test_load_encoder_state_unwraps_state_dict_and_module_prefix(tmp_path):
    torch.save({"state_dict": {"module.model.visual.conv1.weight": torch.ones(2)}}, tmp_path / "w.pt")
    assert set(load_encoder_state(tmp_path / "w.pt")) == {"visual.conv1.weight"}


def test_load_encoder_state_pickled_module_needs_trust(tmp_path):
    clip, _ = load_base()
    torch.save(clip.visual, tmp_path / "module.pt")
    with pytest.raises(ValueError, match="trust_pickle"):
        load_encoder_state(tmp_path / "module.pt")
    assert len(load_encoder_state(tmp_path / "module.pt", trust_pickle=True)) == len(clip.visual.state_dict())


def test_task_vector_rejects_mismatched_keys():
    with pytest.raises(KeyError):
        task_vector({"a": torch.ones(1), "b": torch.ones(1)}, {"a": torch.ones(1)})


def test_compose_rejects_delta_keys_missing_from_base():
    with pytest.raises(KeyError):
        compose_encoder({"visual.w": torch.ones(1)}, [(0.7, {"model.visual.w": torch.ones(1)})])


def _capture_download(monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: calls.append(kw) or "/x")
    return calls


def test_hub_resolve_pins_official_repos(monkeypatch):
    calls = _capture_download(monkeypatch)
    hub.resolve(hub.DEFAULT_MODEL_REPO, "a.safetensors")
    hub.resolve(hub.DEFAULT_GT_REPO, "b.jsonl", "dataset")
    assert [c["revision"] for c in calls] == [hub.RELEASE_REVISION] * 2
    assert calls[1]["repo_id"] == hub.DEFAULT_GT_REPO and calls[1]["repo_type"] == "dataset"


def test_hub_resolve_accepts_explicit_revision(monkeypatch):
    calls = _capture_download(monkeypatch)
    hub.resolve("someone/repo@abc123", "a.safetensors")
    hub.resolve("someone/repo", "a.safetensors")
    assert (calls[0]["repo_id"], calls[0]["revision"]) == ("someone/repo", "abc123")
    assert (calls[1]["repo_id"], calls[1]["revision"]) == ("someone/repo", None)
