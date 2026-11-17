"""Shared fixtures. Golden references come from the original research pipeline and are not distributed.

Set XVEC_RELEASE to a directory containing `model/`, `gt/`, and `golden/`; tests that need it are skipped
otherwise. Set XVEC_DATA_ROOT to the prepared dataset root for data-dependent tests.
"""
import json
import os
from pathlib import Path

import pytest
import torch

RELEASE = Path(os.environ["XVEC_RELEASE"]) if "XVEC_RELEASE" in os.environ else None
TARGETS = ["Cars", "DTD", "EuroSAT", "GTSRB", "RESISC45", "SUN397", "SVHN", "MNIST", "CIFAR100", "STL10"]


class Golden:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.model_dir = root / "model"
        self.gt_dir = root / "gt"
        self.data_root = Path(os.environ["XVEC_DATA_ROOT"]) if "XVEC_DATA_ROOT" in os.environ else None

    def load(self, name: str) -> dict:
        return torch.load(self.root / "golden" / f"{name}.pt", map_location="cpu")

    def load_json(self, name: str):
        return json.loads((self.root / "golden" / f"{name}.json").read_text())


@pytest.fixture(scope="session")
def golden() -> Golden:
    if RELEASE is None or not (RELEASE / "golden").is_dir():
        pytest.skip("XVEC_RELEASE with golden/ not available")
    return Golden(RELEASE)


@pytest.fixture(scope="session")
def model_dir(golden: Golden) -> Path:
    return golden.model_dir
