"""Verification and evaluation data, fetched on first use from the Hugging Face dataset repo, checked against ``FILES``.

Inference needs none of it. The wheel carries only this manifest. ``data_dir()`` is ``$SSCD_ONNX_DATA`` when set (for
example a checkout of the dataset repo), else ``<user cache>/sscd-onnx/data/<revision>``. A file already there with the
listed size and SHA-256 is used as is.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from sscd_onnx.download import download

DATA_REPO = "chadloder/sscd-onnx-data"
DATA_REVISION = "a7178a435a6462659b80892a0866c8773d0c7dd6"
ENV_DIR = "SSCD_ONNX_DATA"

# relative path: (size in bytes, sha256). Generated from the dataset repo at DATA_REVISION.
FILES: dict[str, tuple[int, str]] = {
    "cd10k/distractors1.sha256": (1220109, "37ad0f9a8261b4feeed51b288ffc3d5eb6436b6b2f50277426327acdc3c6f2c4"),
    "cd10k/distractors2.sha256": (1220044, "a0a69e658845110ee5d0ceb6aebf657a645c8bf77f9d188dacd4df0a93589300"),
    "cd10k/distractors3.sha256": (1220269, "999621efd9a4bf4caa522eac28023f0dc52a9622ac1e16f22393f00028a16657"),
    "cd10k/whitening.sha256": (2440357, "a0cdf420750b271fe8effa6a5e0e657aee41c229b055471b1d3595a25204c79e"),
    "copydays.sha256": (180, "f98c572a0d8c41a83f75eba4c80e4edb40d62ea2c83c3570c4e411e39999e009"),
    "parity/flat.sha256": (20749, "c93f5f35331868080791c841c6ede4f7ede3da4e7107a6ed6648ed8f8c0ee34d"),
    "parity/keys.sha256": (57382, "555b061d1a687b5cb95cc8841966024b97d53270728989a26639e9ce79b18809"),
    "parity/reference.npz": (1856813, "1bddc36f66f4fc7c1f72cd33f18e2fbc1115688ec050219e3aceb7d720c47755"),
}
PARITY = ("parity/flat.sha256", "parity/keys.sha256", "parity/reference.npz")


class UnknownDataFileError(KeyError):
    """The requested path is not in ``FILES``."""


def user_cache_dir() -> Path:
    """The platform's per-user cache directory for sscd-onnx."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "sscd-onnx"


def data_dir() -> Path:
    """Where data files are looked up and downloaded to."""
    env = os.environ.get(ENV_DIR)
    return Path(env) if env else user_cache_dir() / "data" / DATA_REVISION


def url(relpath: str) -> str:
    """Download URL of a data file at the pinned revision."""
    return f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REVISION}/{relpath}"


def ensure(relpath: str, log: Callable[[str], None] | None = None) -> Path:
    """Local path of a verified data file, downloading it first if it is missing or does not match ``FILES``.

    Raises:
        UnknownDataFileError: ``relpath`` is not a known data file.
        sscd_onnx.download.IntegrityError: the downloaded file does not match ``FILES``.
    """
    if relpath not in FILES:
        raise UnknownDataFileError(relpath)
    size, sha256 = FILES[relpath]
    dest = data_dir() / relpath
    download(url(relpath), dest, sha256=sha256, size=size, log=log)
    return dest


def manifest(name: str) -> list[tuple[str, str]]:
    """(sha256, key) pairs from the data file ``<name>.sha256``."""
    rows = []
    for line in ensure(f"{name}.sha256").read_text().splitlines():
        if line.strip():
            digest, key = line.split(maxsplit=1)
            rows.append((digest, key))
    return rows


def ensure_all(relpaths: Iterable[str] = FILES, log: Callable[[str], None] | None = None) -> list[Path]:
    """``ensure`` each path; returns the local paths."""
    return [ensure(r, log) for r in relpaths]
