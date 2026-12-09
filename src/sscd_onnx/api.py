"""High-level API: embed images and decide whether two are copies.

```python
from sscd_onnx import SSCD

model = SSCD()                           # downloads and caches the model, picks the runtime
emb = model.embed(["a.jpg", "b.jpg"])    # paths, PIL images or bytes -> [N, 512] unit vectors
model.similarity(emb[0], emb[1])         # cosine
model.is_copy(emb[0], emb[1], threshold=0.37)
```
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from sscd_onnx._deps import require
from sscd_onnx.hashing import sha256_file
from sscd_onnx.models import ensure_model, model_for
from sscd_onnx.preprocess import EMBED_SIZE, ImageSource, load_image, preprocess_batch
from sscd_onnx.runtime import RUNTIMES, Embedder, Runtime, RuntimeMismatchError, auto_candidates

# Cosine at which CD10K strong copies reached 99% precision against 10,000 distractors (fitted in-sample).
# A starting point only: false positives grow with database size, so calibrate on labeled pairs from your own data.
DEFAULT_THRESHOLD = 0.37
THRESHOLD_DOCS = "https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#choose-a-threshold"

RuntimeChoice = Runtime | Literal["auto"]
RUNTIME_CHOICES: tuple[str, ...] = ("auto", *RUNTIMES)

Log = Callable[[str], None]


def _silent(_: str) -> None:
    return None


def open_embedder(runtime: RuntimeChoice = "auto", model: str | Path | None = None, log: Log = _silent) -> Embedder:
    """An ``Embedder`` on ``runtime``, downloading the published graph unless ``model`` is given.

    ``auto`` tries CoreML MLProgram on macOS, TensorRT FP32 then CUDA on NVIDIA, then CPU, and logs the choice. For
    TensorRT it sets ``NVIDIA_TF32_OVERRIDE=0`` when the variable is unset, so FP32 layers do not run as TF32. The
    variable is process-wide: it turns TF32 off for every other CUDA user in the process, such as a PyTorch model. Pass
    ``cuda`` to avoid that; its TF32 setting applies to this session only. An explicit runtime never falls back: it raises ``RuntimeMismatchError`` if it cannot run.
    """
    if runtime != "auto":
        path = Path(model) if model else ensure_model(model_for(runtime), log)
        return Embedder(path, runtime)
    ort = require("onnxruntime", "Running the model")
    errors: list[str] = []
    for candidate in auto_candidates(ort.get_available_providers()):
        if candidate == "trt-fp32":
            os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
        path = Path(model) if model else ensure_model(model_for(candidate), log)
        try:
            emb = Embedder(path, candidate)
        except RuntimeMismatchError as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        if errors:
            log("runtime auto: " + "; ".join(errors))
        log(f"runtime auto: using {candidate} ({path.name})")
        return emb
    raise RuntimeMismatchError("no runtime could run the model: " + "; ".join(errors))


def _unit(v: NDArray[Any]) -> NDArray[np.float64]:
    w = np.asarray(v, dtype=np.float64)
    return np.asarray(w / np.linalg.norm(w, axis=-1, keepdims=True), dtype=np.float64)


class SSCD:
    """SSCD copy-detection descriptors with the recommended preprocessing (EXIF orientation applied).

    Args:
        runtime: ``auto`` (default) or one of ``cpu``, ``coreml``, ``cuda``, ``trt-fp32``, ``trt-fp16``. On a machine
            with TensorRT, ``auto`` sets ``NVIDIA_TF32_OVERRIDE=0`` for the whole process; see ``open_embedder``.
        model: a local ONNX graph; by default the published FP32 graph is downloaded and cached.
        threshold: default cosine for ``is_copy``; see ``DEFAULT_THRESHOLD``.
        log: receives progress messages (download, runtime choice); silent by default.
    """

    def __init__(
        self,
        runtime: RuntimeChoice = "auto",
        model: str | Path | None = None,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        log: Log = _silent,
    ) -> None:
        self.embedder = open_embedder(runtime, model, log)
        self.runtime: Runtime = self.embedder.runtime
        self.threshold = threshold

    @property
    def model_path(self) -> Path:
        """The ONNX graph in use."""
        return self.embedder.model

    def model_sha256(self) -> str:
        """SHA-256 of the ONNX graph in use."""
        return sha256_file(self.embedder.model)

    def embed(self, images: ImageSource | Sequence[ImageSource]) -> NDArray[np.float32]:
        """Embed images given as paths, encoded bytes, file objects or PIL images; returns [N, 512] unit vectors.

        Images are decoded and run one model batch at a time, so memory does not grow with the length of the list.

        Raises:
            sscd_onnx.preprocess.ImageDecodeError: an input is not a decodable image.
        """
        items: list[ImageSource]
        if isinstance(images, (str, Path, bytes, Image.Image)) or hasattr(images, "read"):
            items = [cast("ImageSource", images)]
        else:
            items = list(images)
        step = self.embedder.chunk
        out = [
            self.embedder.embed(preprocess_batch(load_image(s) for s in items[i : i + step]))
            for i in range(0, len(items), step)
        ]
        return np.concatenate(out) if out else np.empty((0, EMBED_SIZE), dtype=np.float32)

    @staticmethod
    def similarity(a: NDArray[Any], b: NDArray[Any]) -> float | NDArray[np.float64]:
        """Cosine similarity: a float for two vectors, an [N, M] matrix for two stacks."""
        s = _unit(a) @ _unit(b).T
        return float(s) if np.ndim(s) == 0 else s

    def is_copy(self, a: NDArray[Any], b: NDArray[Any], threshold: float | None = None) -> bool:
        """True if the cosine of two descriptors reaches ``threshold`` (default: the instance's threshold).

        Raises:
            ValueError: ``a`` or ``b`` is not a single vector; compare stacks with ``similarity``.
        """
        if np.ndim(a) != 1 or np.ndim(b) != 1:
            raise ValueError("is_copy compares two single vectors; use similarity(a, b) >= threshold for stacks")
        return bool(self.similarity(a, b) >= (self.threshold if threshold is None else threshold))
