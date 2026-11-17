import pytest
import torch

from xvec.pipeline import METHODS, build_visual, load_head


def test_methods_are_the_six_table_rows():
    assert METHODS == ("base", "src_ft", "src_ft_star", "tgt_ft", "proposed", "oracle")


def test_unknown_method_raises(model_dir):
    with pytest.raises(ValueError):
        build_visual("nope", "Cars", model_dir)


def test_proposed_matches_research_encoder(golden):
    visual = build_visual("proposed", "Cars", golden.model_dir, lam=0.7)
    sd = visual.state_dict()
    for k, v in golden.load("encoder_cars_proposed").items():
        assert torch.equal(sd[k[len("visual."):]], v), k


def test_base_is_openai_clip(model_dir):
    from xvec.model import load_base

    ref = load_base()[0].visual.state_dict()
    got = build_visual("base", "Cars", model_dir).state_dict()
    assert all(torch.equal(got[k], ref[k]) for k in ref)


def test_load_head_shape(model_dir):
    assert load_head("DTD", model_dir).weight.shape == (47, 512)
