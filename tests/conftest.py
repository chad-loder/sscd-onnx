from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_CHECKOUT = ROOT.parent / "sscd-onnx-data"
# Tests never download: data files come from a local checkout of the dataset repo.
os.environ.setdefault("SSCD_ONNX_DATA", str(DATA_CHECKOUT))


@pytest.fixture
def data_checkout() -> Path:
    d = Path(os.environ["SSCD_ONNX_DATA"])
    if not (d / "parity" / "reference.npz").is_file():
        pytest.skip(f"no dataset checkout at {d}")
    return d


def tiny_model(path: Path, *, batch: int | None, normalize: bool = True, scale: float = 1.0) -> Path:
    """A stand-in graph with the SSCD interface: image [N, 3, 320, 320] -> embedding [N, 512]."""
    n: int | str = batch if batch is not None else "batch"
    rng = np.random.default_rng(0)
    w = helper.make_tensor("w", TensorProto.FLOAT, [3, 512], (rng.standard_normal((3, 512)) * scale).ravel().tolist())
    axes = helper.make_tensor("axes", TensorProto.INT64, [2], [2, 3])
    nodes = [
        helper.make_node("ReduceMean", ["image", "axes"], ["pooled"], keepdims=0),
        helper.make_node("MatMul", ["pooled", "w"], ["raw" if normalize else "embedding"]),
    ]
    if normalize:
        nodes.append(helper.make_node("LpNormalization", ["raw"], ["embedding"], axis=1, p=2))
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [n, 3, 320, 320])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [n, 512])],
        initializer=[w, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


@pytest.fixture
def fixed_model(tmp_path: Path) -> Path:
    return tiny_model(tmp_path / "fixed.onnx", batch=8)


@pytest.fixture
def dynamic_model(tmp_path: Path) -> Path:
    return tiny_model(tmp_path / "dynamic.onnx", batch=None)


@pytest.fixture
def unnormalized_model(tmp_path: Path) -> Path:
    return tiny_model(tmp_path / "raw.onnx", batch=None, normalize=False, scale=3.0)


def artifact_dir() -> Path | None:
    d = os.environ.get("SSCD_ONNX_DIR")
    return Path(d) if d else None
