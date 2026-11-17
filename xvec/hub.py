"""Resolve released files from a local directory or a Hugging Face Hub repository."""
import logging
from pathlib import Path
from typing import Optional, Tuple, Union

logger = logging.getLogger(__name__)

DEFAULT_MODEL_REPO = "yuyay/explainability_vector"
DEFAULT_GT_REPO = "yuyay/explainability_vector_gt"
# Tag of the files the paper's results were reproduced with. The official repos are read at this tag unless
# another revision is given.
RELEASE_REVISION = "v1.0"
_PINNED = {DEFAULT_MODEL_REPO: RELEASE_REVISION, DEFAULT_GT_REPO: RELEASE_REVISION}


def _split_revision(source: str) -> Tuple[str, Optional[str]]:
    """Split ``"user/repo@revision"`` into the repo id and the revision (None if absent)."""
    repo_id, sep, revision = source.partition("@")
    if sep:
        return repo_id, revision
    return repo_id, _PINNED.get(repo_id)


def resolve(source: Union[str, Path], filename: str, repo_type: str = "model") -> Path:
    """Return a local path to ``filename``.

    Args:
        source: A local directory that mirrors the release layout, or a Hub repo id. A revision (tag,
            branch, or commit) can be given as ``"user/repo@revision"``. The official repos default to
            ``RELEASE_REVISION``, other repos to their main branch.
        filename: Path of the file inside the release, e.g. ``vectors/ViT-B-32/imagenet.safetensors``.
        repo_type: ``"model"`` or ``"dataset"`` when ``source`` is a Hub repo id.

    Raises:
        FileNotFoundError: If ``source`` is a local directory that lacks ``filename``.
    """
    local = Path(source)
    if local.is_dir():
        path = local / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download

    repo_id, revision = _split_revision(str(source))
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision))
