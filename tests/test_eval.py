from __future__ import annotations

import numpy as np
import pytest

from sscd_onnx._upstream import score_ap_from_ranks_1
from sscd_onnx.eval_cd10k import N_ORIGINAL, K, codec, copydays_order, strong_map


def fake_names() -> np.ndarray:
    originals = [f"original/{2000 + i:04d}00.jpg" for i in range(N_ORIGINAL)]
    strongs = [f"strong/{2000 + i % N_ORIGINAL:04d}{i // N_ORIGINAL + 1:02d}.jpg" for i in range(229)]
    return np.array(originals + strongs)


def test_ap_reference_values() -> None:
    assert score_ap_from_ranks_1([0], 1) == 1.0
    assert score_ap_from_ranks_1([], 3) == 0.0
    assert score_ap_from_ranks_1([1], 1) == pytest.approx(0.25)


def test_metric_controls() -> None:
    names = fake_names()
    originals, strongs = copydays_order(names)
    perfect = np.full((386, K), 10_000)
    perfect[:N_ORIGINAL, 0] = np.arange(N_ORIGINAL)
    for qn, q in enumerate(strongs):
        pos = [j for j, b in enumerate(originals) if b[:4] == q[:4]]
        perfect[N_ORIGINAL + qn, : len(pos)] = pos
    res = strong_map(names, perfect)
    assert res["strong mAP"] == pytest.approx(1.0)
    assert res["original mAP"] == pytest.approx(1.0)
    rand = np.random.default_rng(0).integers(0, 10_157, (386, K))
    assert strong_map(names, rand)["strong mAP"] < 0.05


def test_codec_rejects_singular_whitening() -> None:
    train = np.zeros((100, 512), np.float32)
    train[:, 0] = np.arange(100)
    with pytest.raises(ValueError, match="singular"):
        codec("PCAW512", train)


def test_pca_codec_outputs_unit_rows() -> None:
    rng = np.random.default_rng(0)
    f = codec("PCA512", rng.standard_normal((2000, 512)).astype(np.float32))
    y = f(rng.standard_normal((5, 512)))
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1, atol=1e-5)
