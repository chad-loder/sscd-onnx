"""The published ONNX graphs, downloaded on first use and checked against ``MODELS``.

Sources, tried in order: the Hugging Face model repo at ``MODEL_REVISION``, then the GitHub Release for this package
version. Both carry byte-identical files, so the same size and SHA-256 check applies to either.
``$SSCD_ONNX_MODEL_SOURCE`` (``hf`` or ``github``) restricts downloads to one source.

The cache is ``$SSCD_ONNX_MODELS`` when set, else ``<user cache>/sscd-onnx/models/<revision>``. A file already there
with the listed size and SHA-256 is used as is.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from sscd_onnx._version import __version__
from sscd_onnx.data import user_cache_dir
from sscd_onnx.download import DownloadError, download, matches

MODEL_REPO = "chadloder/sscd-onnx"
MODEL_REVISION = "64cf75b8702a1aeb196477dfbd115f099e4e0da4"
GITHUB_REPO = "chad-loder/sscd-onnx"
ENV_DIR = "SSCD_ONNX_MODELS"
ENV_SOURCE = "SSCD_ONNX_MODEL_SOURCE"
SOURCES = ("hf", "github")

FP32 = "sscd_disc_mixup_fp32.onnx"
FP32_B8 = "sscd_disc_mixup_fp32_b8.onnx"

# file name: (size in bytes, sha256); the sha256 values are the repo's SHA256SUMS.
MODELS: dict[str, tuple[int, str]] = {
    FP32: (98152742, "c3c0732a3113bf29858902431e3fdbf054687e3c6ad621954775797dfc9d656a"),
    FP32_B8: (98152726, "1c8842ee77ffd7270395cfbb9cbec87c6ff0a290b5f4d61419a92602cd693a80"),
}


class UnknownModelError(KeyError):
    """The requested file is not in ``MODELS``."""


class ModelUnavailableError(DownloadError):
    """No source delivered a verified copy; ``failures`` holds (url, reason) for every source tried."""

    def __init__(self, name: str, failures: list[tuple[str, str]]) -> None:
        tried = "; ".join(f"{url}: {reason}" for url, reason in failures)
        super().__init__(f"could not obtain {name}: {tried}")
        self.failures = failures


def model_dir() -> Path:
    """Where model files are looked up and downloaded to."""
    env = os.environ.get(ENV_DIR)
    return Path(env) if env else user_cache_dir() / "models" / MODEL_REVISION


def model_for(runtime: str) -> str:
    """The graph to use on ``runtime``: CoreML needs the fixed-batch graph to run it in one partition."""
    return FP32_B8 if runtime == "coreml" else FP32


def source_urls(name: str) -> list[str]:
    """Download URLs for ``name`` in the order tried, honoring ``$SSCD_ONNX_MODEL_SOURCE``.

    Raises:
        ValueError: ``$SSCD_ONNX_MODEL_SOURCE`` is set to something other than ``hf`` or ``github``.
    """
    urls = {
        "hf": f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}",
        "github": f"https://github.com/{GITHUB_REPO}/releases/download/v{__version__}/{name}",
    }
    forced = os.environ.get(ENV_SOURCE, "").strip().lower()
    if not forced:
        return [urls[s] for s in SOURCES]
    if forced not in urls:
        raise ValueError(f"{ENV_SOURCE} must be one of {SOURCES}, got {forced!r}")
    return [urls[forced]]


def ensure_model(name: str, log: Callable[[str], None] | None = None) -> Path:
    """Local path of a verified model file, downloading it first if it is missing or does not match ``MODELS``.

    Raises:
        UnknownModelError: ``name`` is not a published graph.
        ModelUnavailableError: every source failed or delivered a file that does not match ``MODELS``.
    """
    import urllib3
    from pyhaul import HaulError

    if name not in MODELS:
        raise UnknownModelError(name)
    size, sha256 = MODELS[name]
    dest = model_dir() / name
    if matches(dest, sha256, size):
        return dest
    failures: list[tuple[str, str]] = []
    for url in source_urls(name):
        try:
            download(url, dest, sha256=sha256, size=size, log=log)
        except (DownloadError, HaulError, urllib3.exceptions.HTTPError, OSError) as exc:
            failures.append((url, f"{type(exc).__name__}: {exc}"))
            if log:
                log(f"{url} failed: {exc}")
            continue
        return dest
    raise ModelUnavailableError(name, failures)
