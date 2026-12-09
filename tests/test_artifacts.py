"""Checks against the real exported graphs; skipped unless the inputs are available.

SSCD_WEIGHTS: path to sscd_disc_mixup.torchvision.pt (export reproduces SHA256SUMS).
SSCD_ONNX_DIR: directory with exported graphs; SSCD_PARITY_IMAGES: the parity images (``sscd-onnx verify`` downloads them).
SSCD_WEIGHTS + SSCD_PARITY_IMAGES: the reference builder reproduces the published float64 reference.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sscd_onnx.hashing import read_sums

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.weights
@pytest.mark.skipif(not os.environ.get("SSCD_WEIGHTS"), reason="SSCD_WEIGHTS not set")
def test_export_reproduces_sha256sums(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from sscd_onnx.export import export

    sums = export(tmp_path, Path(os.environ["SSCD_WEIGHTS"]), fp16=True)
    assert sums == read_sums(ROOT / "SHA256SUMS")


@pytest.mark.weights
@pytest.mark.skipif(
    not (os.environ.get("SSCD_WEIGHTS") and os.environ.get("SSCD_PARITY_IMAGES")),
    reason="SSCD_WEIGHTS / SSCD_PARITY_IMAGES not set",
)
@pytest.mark.usefixtures("data_checkout")
def test_reference_builder_reproduces_published_reference(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import numpy as np

    from sscd_onnx.data import ensure
    from sscd_onnx.reference import build

    path = build(Path(os.environ["SSCD_WEIGHTS"]), Path(os.environ["SSCD_PARITY_IMAGES"]), tmp_path, fetch=False)
    got, published = np.load(path), np.load(ensure("parity/reference.npz"))
    assert list(got["keys"]) == list(published["keys"])
    assert (got["flat"] == published["flat"]).all()
    assert np.abs(got["emb"] - published["emb"]).max() <= 1e-12


@pytest.mark.artifacts
@pytest.mark.skipif(
    not (os.environ.get("SSCD_ONNX_DIR") and os.environ.get("SSCD_PARITY_IMAGES")),
    reason="SSCD_ONNX_DIR / SSCD_PARITY_IMAGES not set",
)
@pytest.mark.parametrize(
    ("name", "verdict"),
    [
        ("sscd_disc_mixup_fp32.onnx", True),
        ("sscd_disc_mixup_fp32_b8.onnx", True),
    ],
)
@pytest.mark.usefixtures("data_checkout")
def test_verify_cpu(name: str, verdict: bool) -> None:
    from sscd_onnx.verify import verify

    d = Path(os.environ["SSCD_ONNX_DIR"])
    rep = verify(
        d / name,
        "cpu",
        Path(os.environ["SSCD_PARITY_IMAGES"]),
        sha256=read_sums(ROOT / "SHA256SUMS")[name],
        bound_name=None,
        fetch=False,
    )
    assert (not rep.failures) is verdict, rep.failures
    assert rep.checks["mutant_bgr_min_cos"] < 0.9
    assert rep.checks["guard_rejects_nonfinite_input"] is True
