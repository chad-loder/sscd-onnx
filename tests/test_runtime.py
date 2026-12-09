from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from sscd_onnx.runtime import (
    Embedder,
    GuardError,
    Runtime,
    RuntimeMismatchError,
    check_environment,
    check_input,
    check_output,
    providers,
)

ort = pytest.importorskip("onnxruntime")


def batch(n: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, 3, 320, 320)).astype(np.float32)


def test_fixed_batch_pads_last_batch(fixed_model: Path) -> None:
    emb = Embedder(fixed_model)
    assert emb.fixed_batch == 8
    x = batch(11)
    e = emb.embed(x)
    assert e.shape == (11, 512)
    np.testing.assert_allclose(e[:3], emb.embed(x[:3]), rtol=0, atol=1e-6)


@pytest.mark.parametrize("n", [1, 3, 11])
def test_dynamic_batch_matches_single_rows(dynamic_model: Path, n: int) -> None:
    emb = Embedder(dynamic_model, max_batch=4)
    x = batch(n)
    e = emb.embed(x)
    ones = np.concatenate([emb.embed(x[i : i + 1]) for i in range(n)])
    np.testing.assert_allclose(e, ones, rtol=0, atol=1e-6)


def test_rejects_nonfinite_input(dynamic_model: Path) -> None:
    x = batch(3)
    x[1, 0, 5, 5] = np.nan
    x[2, 2, 0, 0] = np.inf
    with pytest.raises(GuardError) as err:
        Embedder(dynamic_model).embed(x)
    assert err.value.rows == [1, 2]


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((2, 3, 224, 224), np.float32),
        np.zeros((3, 320, 320), np.float32),
        np.zeros((2, 3, 320, 320), np.float64),
        [[0.0]],
    ],
)
def test_rejects_bad_shape_dtype(x: object) -> None:
    with pytest.raises(GuardError):
        check_input(x)


def test_output_guard_rejects_non_unit(unnormalized_model: Path) -> None:
    with pytest.raises(GuardError, match="unit norm"):
        Embedder(unnormalized_model).embed(batch(2))


def test_output_guard_rejects_zero_and_nan() -> None:
    e = np.zeros((3, 512), np.float32)
    e[0, 0] = 1.0
    with pytest.raises(GuardError) as err:
        check_output(e, 1e-5)
    assert err.value.rows == [1, 2]
    e[1, 0] = np.nan
    with pytest.raises(GuardError, match="non-finite"):
        check_output(e, 1e-5)


def test_trt_fp32_requires_tf32_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    with pytest.raises(RuntimeMismatchError, match="NVIDIA_TF32_OVERRIDE"):
        check_environment("trt-fp32")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    check_environment("trt-fp32")


def test_dynamic_trt_gets_profile_shapes() -> None:
    opts = providers("trt-fp32", dynamic=True, max_batch=32)[0]
    assert isinstance(opts, tuple)
    assert opts[1]["trt_profile_max_shapes"] == "image:32x3x320x320"
    assert opts[1]["trt_fp16_enable"] == "False"


@pytest.mark.skipif(
    "CUDAExecutionProvider" in (ort.get_available_providers() if importlib.util.find_spec("onnxruntime") else []),
    reason="CUDA is available here",
)
def test_fallback_is_an_error(dynamic_model: Path) -> None:
    with pytest.raises((RuntimeMismatchError, ValueError, RuntimeError)):
        Embedder(dynamic_model, "cuda")


def test_unknown_runtime(dynamic_model: Path) -> None:
    with pytest.raises(ValueError, match="runtime"):
        Embedder(dynamic_model, cast("Runtime", "vulkan"))
