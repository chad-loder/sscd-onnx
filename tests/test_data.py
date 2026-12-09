from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from sscd_onnx.data import FILES, PARITY, ensure, manifest
from sscd_onnx.download import matches
from sscd_onnx.fetch import CD10K_SETS

HEX64 = re.compile(r"^[0-9a-f]{64}$")

pytestmark = pytest.mark.usefixtures("data_checkout")


def test_checkout_matches_manifest(data_checkout: Path) -> None:
    for relpath, (size, sha256) in FILES.items():
        assert matches(data_checkout / relpath, sha256, size), relpath
    assert set(PARITY) <= set(FILES)


def test_cd10k_manifests() -> None:
    expected = {"whitening": 20_000, "distractors1": 10_000, "distractors2": 10_000, "distractors3": 10_000}
    seen: set[str] = set()
    for name in CD10K_SETS:
        rows = manifest(f"cd10k/{name}")
        assert len(rows) == expected[name]
        for digest, key in rows:
            assert HEX64.match(digest)
            assert key.startswith("data/images/")
            assert key.endswith(".jpg")
        keys = {k for _, k in rows}
        assert not keys & seen
        seen |= keys


def test_copydays_manifest() -> None:
    names = sorted(k for _, k in manifest("copydays"))
    assert names == ["copydays_original.tar.gz", "copydays_strong.tar.gz"]


def test_parity_reference() -> None:
    ref = np.load(ensure("parity/reference.npz"))
    keys = [k for _, k in manifest("parity/keys")]
    flat = {k for _, k in manifest("parity/flat")}
    assert list(ref["keys"]) == keys
    assert len(keys) == 470
    assert [k in flat for k in keys] == ref["flat"].tolist()
    assert int(ref["flat"].sum()) == 170
    assert ref["emb"].dtype == np.float64
    assert ref["emb"].shape == (470, 512)
    np.testing.assert_allclose(np.linalg.norm(ref["emb"], axis=1), 1, atol=1e-12)
    assert str(ref["weights_sha256"]).startswith("e8495acf")
