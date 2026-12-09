"""ONNX Runtime sessions for the SSCD graphs, with provider presets and input/output guards.

``Embedder.embed`` refuses non-finite input and returns only finite, unit-norm descriptors. Both guards exist because
some runtimes hide failures: CoreML and TensorRT FP16 turn NaN or infinite pixels into normal-looking unit vectors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from sscd_onnx._deps import require
from sscd_onnx.preprocess import EMBED_SIZE, INPUT_SIZE

Runtime = Literal["cpu", "coreml", "cuda", "trt-fp32", "trt-fp16"]
RUNTIMES: tuple[Runtime, ...] = get_args(Runtime)

EXPECTED_PROVIDER: dict[Runtime, str] = {
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "trt-fp32": "TensorrtExecutionProvider",
    "trt-fp16": "TensorrtExecutionProvider",
}
INPUT_NAME = "image"
OUTPUT_NAME = "embedding"
NORM_TOLERANCE = {"float32": 1e-5, "float16": 1e-3}
DEFAULT_MAX_BATCH = 64

ProviderSpec = str | tuple[str, dict[str, str]]


class GuardError(ValueError):
    """Input or output failed a guard; ``rows`` holds the offending row indices."""

    def __init__(self, message: str, rows: list[int] | None = None) -> None:
        super().__init__(message)
        self.rows = rows or []


class RuntimeMismatchError(RuntimeError):
    """The session would not run on the requested runtime, or the environment would change its arithmetic."""


def providers(runtime: Runtime, *, dynamic: bool = False, max_batch: int = DEFAULT_MAX_BATCH) -> list[ProviderSpec]:
    """Provider list for ``runtime``.

    ``cuda`` disables TF32. ``trt-fp32`` also needs ``NVIDIA_TF32_OVERRIDE=0`` in the process environment before CUDA
    initializes, because the TensorRT provider has no option for it; ``Embedder`` checks this. ``dynamic`` adds the
    TensorRT optimization profile a dynamic-batch graph needs.
    """
    cuda: ProviderSpec = ("CUDAExecutionProvider", {"use_tf32": "0"})
    if runtime == "cpu":
        return ["CPUExecutionProvider"]
    if runtime == "coreml":
        # MLProgram: the default NeuralNetwork format computes in reduced precision on the GPU.
        return [
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
            "CPUExecutionProvider",
        ]
    if runtime == "cuda":
        return [cuda]
    trt: dict[str, str] = {"trt_fp16_enable": "True" if runtime == "trt-fp16" else "False"}
    if dynamic:
        shape = f"x3x{INPUT_SIZE}x{INPUT_SIZE}"
        trt |= {
            "trt_profile_min_shapes": f"{INPUT_NAME}:1{shape}",
            "trt_profile_opt_shapes": f"{INPUT_NAME}:{min(8, max_batch)}{shape}",
            "trt_profile_max_shapes": f"{INPUT_NAME}:{max_batch}{shape}",
        }
    return [("TensorrtExecutionProvider", trt), cuda]


def auto_candidates(available: list[str], platform: str | None = None) -> list[Runtime]:
    """Runtimes ``auto`` tries, best first: CoreML MLProgram on macOS; TensorRT FP32, then CUDA, on NVIDIA; CPU last.

    TensorRT FP32 is skipped when ``NVIDIA_TF32_OVERRIDE`` is set to anything but ``0``: it would run as TF32.
    """
    out: list[Runtime] = []
    if (platform or sys.platform) == "darwin" and "CoreMLExecutionProvider" in available:
        out.append("coreml")
    if "TensorrtExecutionProvider" in available and os.environ.get("NVIDIA_TF32_OVERRIDE") in (None, "0"):
        out.append("trt-fp32")
    if "CUDAExecutionProvider" in available:
        out.append("cuda")
    out.append("cpu")
    return out


def check_environment(runtime: Runtime) -> None:
    """Raise if the process environment would silently change the runtime's precision."""
    if runtime == "trt-fp32" and os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeMismatchError("trt-fp32 needs NVIDIA_TF32_OVERRIDE=0; without it TensorRT FP32 layers run as TF32")


def check_output(e: NDArray[np.floating[Any]], tolerance: float) -> None:
    """Raise ``GuardError`` unless every row is finite with |‖e‖ - 1| ≤ ``tolerance``."""
    finite = np.isfinite(e).all(axis=1)
    if not finite.all():
        rows = np.flatnonzero(~finite).tolist()
        raise GuardError(f"non-finite embedding rows {rows[:10]}", rows)
    err = np.abs(np.linalg.norm(e.astype(np.float64), axis=1) - 1.0)
    bad = err > tolerance
    if bad.any():
        rows = np.flatnonzero(bad).tolist()
        raise GuardError(f"embedding rows {rows[:10]} miss unit norm by up to {err.max():.2e}", rows)


def check_input(x: object) -> NDArray[np.float32]:
    """Return ``x`` as float32 [N, 3, 320, 320], or raise ``GuardError`` for a wrong shape or non-finite values."""
    if not isinstance(x, np.ndarray):
        raise GuardError(f"expected a numpy array, got {type(x).__name__}")
    if x.ndim != 4 or x.shape[1:] != (3, INPUT_SIZE, INPUT_SIZE):  # noqa: PLR2004
        raise GuardError(f"expected shape [N, 3, {INPUT_SIZE}, {INPUT_SIZE}], got {list(x.shape)}")
    if x.dtype not in (np.float32, np.float16):
        raise GuardError(f"expected float32 input, got {x.dtype}")
    finite = np.isfinite(x).reshape(len(x), -1).all(axis=1)
    if not finite.all():
        rows = np.flatnonzero(~finite).tolist()
        raise GuardError(f"non-finite input rows {rows[:10]}", rows)
    return np.ascontiguousarray(x, dtype=np.float32)


class Embedder:
    """One ONNX Runtime session on one runtime, with guarded batched inference.

    Raises ``RuntimeMismatchError`` when ONNX Runtime falls back from the requested provider (for example TensorRT
    missing, so CUDA runs instead), or when the model's input and output do not match the SSCD contract.
    """

    def __init__(
        self,
        model: str | Path,
        runtime: Runtime = "cpu",
        *,
        max_batch: int = DEFAULT_MAX_BATCH,
        session_options: Any = None,
    ) -> None:
        ort = require("onnxruntime", "Running the model")

        if runtime not in RUNTIMES:
            raise ValueError(f"runtime must be one of {RUNTIMES}, got {runtime!r}")
        check_environment(runtime)
        available = ort.get_available_providers()
        if EXPECTED_PROVIDER[runtime] not in available:
            hint = (
                " Install 'sscd-onnx[gpu]' for CUDA and TensorRT."
                if runtime in ("cuda", "trt-fp32", "trt-fp16")
                else ""
            )
            raise RuntimeMismatchError(
                f"runtime {runtime!r} needs {EXPECTED_PROVIDER[runtime]}, which this onnxruntime build does not have "
                f"(available: {', '.join(available)}).{hint}"
            )
        self.runtime: Runtime = runtime
        self.model = Path(model)
        probe = ort.InferenceSession(str(self.model), providers=["CPUExecutionProvider"])
        dynamic = not isinstance(probe.get_inputs()[0].shape[0], int)
        del probe
        self.session = ort.InferenceSession(
            str(self.model), session_options, providers=providers(runtime, dynamic=dynamic, max_batch=max_batch)
        )
        active = self.session.get_providers()[0]
        if active != EXPECTED_PROVIDER[runtime]:
            raise RuntimeMismatchError(f"requested {EXPECTED_PROVIDER[runtime]}, session runs on {active}")
        inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
        if inp.name != INPUT_NAME or list(inp.shape[1:]) != [3, INPUT_SIZE, INPUT_SIZE]:
            raise RuntimeMismatchError(f"input {inp.name} {inp.shape} is not {INPUT_NAME} [N, 3, 320, 320]")
        if out.name != OUTPUT_NAME or out.shape[1] != EMBED_SIZE:
            raise RuntimeMismatchError(f"output {out.name} {out.shape} is not {OUTPUT_NAME} [N, 512]")
        self.dtype: type[np.floating[Any]] = np.float16 if inp.type == "tensor(float16)" else np.float32
        self.fixed_batch: int | None = inp.shape[0] if isinstance(inp.shape[0], int) else None
        self.chunk = self.fixed_batch or max_batch
        self.tolerance = NORM_TOLERANCE["float16" if self.dtype is np.float16 else "float32"]

    def run_unguarded(self, x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
        """Run the graph on [N, 3, 320, 320] with no input or output checks; pads the last batch of a fixed graph."""
        outs = []
        for i in range(0, len(x), self.chunk):
            c = x[i : i + self.chunk]
            n = len(c)
            if self.fixed_batch and n < self.fixed_batch:
                c = np.concatenate([c, np.zeros((self.fixed_batch - n, *c.shape[1:]), c.dtype)])
            res = self.session.run([OUTPUT_NAME], {INPUT_NAME: c.astype(self.dtype)})[0]
            outs.append(np.asarray(res)[:n].astype(np.float32))
        if not outs:
            return np.empty((0, EMBED_SIZE), dtype=np.float32)
        return np.concatenate(outs)

    def embed(self, x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
        """Embed preprocessed images [N, 3, 320, 320] into unit vectors [N, 512].

        Raises:
            GuardError: non-finite or misshapen input, or an output row that is non-finite or not unit norm.
        """
        e = self.run_unguarded(check_input(x))
        check_output(e, self.tolerance)
        return e
