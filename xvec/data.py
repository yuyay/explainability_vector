"""Datasets paired with released patch-level GT attributions.

Each released split has a manifest: ``gt/{dataset}/{split}.jsonl`` lists the samples in order (an image
path relative to the data root, or ``idx:<n>`` for torchvision array datasets), and
``gt/{dataset}/{split}.safetensors`` stores the matching 7x7 GT attributions and labels.

Images are preprocessed along the same path as the original implementation, which resized images
jointly with an attribution channel. The tensor dtype of that path (``meta.json: attr_dtype``) is
reproduced so that pixel values match exactly.
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torchvision
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from xvec import hub

logger = logging.getLogger(__name__)

_SIZE_CHECK_SAMPLES = 16


def _mnist(root: Path, split: str):
    return torchvision.datasets.MNIST(root=str(root), train=split == "train", download=False)


def _svhn(root: Path, split: str):
    return torchvision.datasets.SVHN(root=str(root / "svhn"), split=split, download=False)


def _cifar100(root: Path, split: str):
    return torchvision.datasets.CIFAR100(root=str(root), train=split == "train", download=False)


def _stl10(root: Path, split: str):
    return torchvision.datasets.STL10(root=str(root / "stl10"), split=split, download=False)


TORCHVISION_DATASETS: Dict[str, Callable] = {
    "MNIST": _mnist, "SVHN": _svhn, "CIFAR100": _cifar100, "STL10": _stl10,
}


@dataclass(frozen=True)
class Manifest:
    """Ordered sample list of one released split."""

    dataset: str
    split: str
    ids: List[str]
    labels: torch.Tensor
    gt: torch.Tensor
    sizes: List[Tuple[int, int]]
    attr_dtype: str

    @classmethod
    def load(cls, gt_source: Union[str, Path], dataset: str, split: str) -> "Manifest":
        tensors = load_file(str(hub.resolve(gt_source, f"{dataset}/{split}.safetensors", "dataset")))
        meta = json.loads(hub.resolve(gt_source, f"{dataset}/meta.json", "dataset").read_text())
        ids, sizes = [], []
        with open(hub.resolve(gt_source, f"{dataset}/{split}.jsonl", "dataset")) as f:
            for line in f:
                row = json.loads(line)
                ids.append(row["id"])
                sizes.append(tuple(row["size"]))
        if len(ids) != len(tensors["labels"]):
            raise ValueError(f"{dataset}/{split}: manifest has {len(ids)} rows but {len(tensors['labels'])} labels")
        return cls(dataset, split, ids, tensors["labels"], tensors["gt"], sizes, meta["attr_dtype"])


def preprocess_like_research(img: np.ndarray, val_preprocess, attr_dtype: str) -> torch.Tensor:
    """Preprocess a uint8 image array [C, H, W] (C = 1 or 3) exactly as the original implementation.

    The original code resized and center-cropped a float tensor (image stacked with an attribution
    channel), cast the result back to uint8, and then applied the remaining CLIP transforms.
    """
    data = torch.from_numpy(img.astype(np.dtype(attr_dtype)))
    for t in val_preprocess.transforms[:2]:  # Resize, CenterCrop
        data = t(data)
    arr = np.transpose(data.numpy(), (1, 2, 0)).astype(np.uint8)
    pil = Image.fromarray(arr.squeeze(-1)) if arr.shape[-1] == 1 else Image.fromarray(arr)
    for t in val_preprocess.transforms[2:]:  # convert-to-RGB, ToTensor, Normalize
        pil = t(pil)
    return pil


class GTDataset(Dataset):
    """Yields ``(image [3,224,224], label, gt [1,7,7])`` in manifest order."""

    def __init__(self, manifest: Manifest, data_root: Path, val_preprocess, array_source=None) -> None:
        self.manifest = manifest
        self.data_root = Path(data_root)
        self.val_preprocess = val_preprocess
        self.array_source = array_source

    def __len__(self) -> int:
        return len(self.manifest.ids)

    def _raw(self, i: int) -> np.ndarray:
        sid = self.manifest.ids[i]
        if sid.startswith("idx:"):
            data = self.array_source.data[int(sid[4:])]
            data = data.numpy() if torch.is_tensor(data) else np.asarray(data)
            if data.ndim == 2:
                return data[np.newaxis]
            return np.transpose(data, (2, 0, 1)) if data.shape[-1] == 3 else data
        with Image.open(self.data_root / sid) as im:
            return np.array(im.convert("RGB")).transpose(2, 0, 1)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int, torch.Tensor]:
        image = preprocess_like_research(self._raw(i), self.val_preprocess, self.manifest.attr_dtype)
        return image, int(self.manifest.labels[i]), self.manifest.gt[i].unsqueeze(0)


def _array_labels(source) -> np.ndarray:
    for name in ("targets", "labels"):
        if hasattr(source, name):
            return np.asarray(getattr(source, name))
    raise AttributeError(type(source).__name__)


def load_split(
    dataset: str,
    split: str,
    data_root: Union[str, Path],
    gt_source: Union[str, Path],
    val_preprocess,
) -> GTDataset:
    """Load one released split and check that the local data matches its manifest.

    Raises:
        ValueError: If a listed image is missing, or labels of a torchvision dataset disagree.
    """
    data_root = Path(data_root)
    manifest = Manifest.load(gt_source, dataset, split)
    array_source: Optional[object] = None
    if dataset in TORCHVISION_DATASETS:
        array_source = TORCHVISION_DATASETS[dataset](data_root, split)
        labels = _array_labels(array_source)
        if len(labels) != len(manifest.ids):
            raise ValueError(f"{dataset}/{split}: {len(labels)} local samples, manifest expects {len(manifest.ids)}")
        bad = np.nonzero(labels != manifest.labels.numpy())[0]
        if len(bad):
            raise ValueError(f"{dataset}/{split}: label mismatch at {manifest.ids[bad[0]]}")
    else:
        for sid in manifest.ids:
            if not (data_root / sid).is_file():
                raise ValueError(f"{dataset}/{split}: missing image {sid} under {data_root}")
        for sid, size in list(zip(manifest.ids, manifest.sizes))[:_SIZE_CHECK_SAMPLES]:
            with Image.open(data_root / sid) as im:
                if tuple(im.size) != tuple(size):
                    logger.warning("%s/%s: %s has size %s, expected %s; see docs/prepare_data.md",
                                   dataset, split, sid, im.size, tuple(size))
                    break
    return GTDataset(manifest, data_root, val_preprocess, array_source)


def make_loader(ds: GTDataset, batch_size: int = 128, shuffle: bool = False, num_workers: int = 8) -> DataLoader:
    """Wrap a GTDataset in a DataLoader (evaluation uses batch_size=128, shuffle=False)."""
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
