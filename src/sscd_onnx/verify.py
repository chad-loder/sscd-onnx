"""Check one SSCD ONNX graph on one runtime against Meta's reference model; exit non-zero on any failure.

Reference: Meta's original ``sscd_disc_mixup`` arithmetic computed in float64 (``sscd-onnx reference``) on the public
parity set, 470 YFCC100M images: 170 low-detail images (solid colors, blank frames), where reduced precision shows
first, and 300 seeded random photos. Checks:

1. artifact SHA-256, when an expected value is given
2. the session runs on the requested provider (no silent fallback); CoreML claims the whole graph in one partition;
   ``trt-fp32`` runs with ``NVIDIA_TF32_OVERRIDE=0``
3. parity: every row finite and unit norm, renormalized float64 cosine ≥ bound, max |Δ| ≤ bound (FP32)
4. no copy/non-copy decision flips at 0.30 / 0.368 / 0.45 over all parity pairs
5. guards: an input with a NaN or infinite pixel is rejected; the raw runtime result is recorded
6. negative controls: BGR input and missing normalization must fail the cosine bound (proves the check has power)
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sscd_onnx.data import ensure, user_cache_dir
from sscd_onnx.fetch import fetch_yfcc
from sscd_onnx.hashing import sha256_file
from sscd_onnx.preprocess import MEAN, STD, preprocess, reference_loader
from sscd_onnx.runtime import Embedder, GuardError, Runtime, RuntimeMismatchError, providers

THRESHOLDS = (0.30, 0.368, 0.45)


@dataclass(frozen=True)
class Bound:
    """Pass criteria for one precision."""

    min_cos: float
    max_abs: float | None


# FP32 max |Δ| is twice the worst correct FP32 runtime measured against the float64 reference (CoreML MLProgram and
# PyTorch CPU, 2.0e-5 and 2.1e-5 on near-flat images; ONNX Runtime CPU 7.4e-6). Tightening it fails correct FP32.
BOUNDS = {"fp32": Bound(min_cos=0.9999, max_abs=4e-5), "fp16": Bound(min_cos=0.999, max_abs=None)}


@dataclass
class Report:
    """Collected results; ``failures`` empty means PASS."""

    model: str
    runtime: str
    bound: str
    checks: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    versions: dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        """Record a failure."""
        self.failures.append(msg)


def versions(runtime: Runtime) -> dict[str, Any]:
    """Runtime, GPU, driver and TensorRT versions the verdict depends on."""
    import onnxruntime as ort

    v: dict[str, Any] = {
        "onnxruntime": ort.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "providers": str(providers(runtime)),
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "gpu": None,
        "tensorrt": None,
    }
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        v["gpu"] = q.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    for lib in ("libnvinfer.so.10", "libnvinfer.10.dylib"):
        try:
            n = ctypes.CDLL(lib).getInferLibVersion()  # MAJOR * 10000 + MINOR * 100 + PATCH
        except (OSError, AttributeError):
            continue
        v["tensorrt"] = f"{n // 10000}.{n // 100 % 100}.{n % 100}"
        break
    return v


_PROBE = """
import sys, onnxruntime as ort
so = ort.SessionOptions(); so.log_severity_level = 0
ort.InferenceSession(sys.argv[1], so, providers=[("CoreMLExecutionProvider", {"ModelFormat": "MLProgram"}),
                                                 "CPUExecutionProvider"])
"""


def coreml_partitions(model: Path) -> tuple[int | None, list[str]]:
    """(number of CoreML partitions, op types CoreML declined), parsed from ONNX Runtime's verbose session log."""
    r = subprocess.run([sys.executable, "-c", _PROBE, str(model)], capture_output=True, text=True, check=False)  # noqa: S603
    log = r.stdout + r.stderr
    parts = re.findall(r"number of partitions supported by CoreML:\s*(\d+)", log)
    declined = sorted(set(re.findall(r"Operator type: \[(\w+)\][^\n]*supported: \[0\]", log)))
    return (int(parts[-1]) if parts else None), declined


def _unit(v: NDArray[Any]) -> NDArray[np.float64]:
    w = v.astype(np.float64)
    return np.asarray(w / np.linalg.norm(w, axis=1, keepdims=True), dtype=np.float64)


def cosines(e: NDArray[Any], ref: NDArray[Any]) -> NDArray[np.float64]:
    """Renormalized float64 cosine from the difference, accurate far below 1e-7."""
    return np.asarray(1 - ((_unit(e) - _unit(ref)) ** 2).sum(1) / 2, dtype=np.float64)


def pair_scores(v: NDArray[Any]) -> NDArray[np.float64]:
    """All upper-triangle pairwise cosines."""
    u = _unit(v)
    s = u @ u.T
    return s[np.triu_indices(len(u), 1)]


def _silent(_msg: str) -> None:
    pass


def parity_inputs(
    images: Path, *, fetch: bool, log: Callable[[str], None] = _silent
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.bool_]]:
    """(inputs, float64 reference embeddings, near-flat mask) for the parity set; images looked up by basename."""
    ref = np.load(ensure("parity/reference.npz"))
    if fetch:
        log(f"fetching {len(ref['keys'])} parity images into {images}")
        failed = fetch_yfcc("parity/keys", images, log=log)
        if failed:
            raise FileNotFoundError(f"could not fetch {len(failed)} parity images, first {failed[0]}")
    log(f"decoding and resizing {len(ref['keys'])} images")
    x = np.stack([preprocess(reference_loader(images / Path(str(k)).name)) for k in ref["keys"]])
    return x, ref["emb"].astype(np.float64), ref["flat"].astype(bool)


def check_parity(rep: Report, e: NDArray[Any], ref: NDArray[Any], flat: NDArray[np.bool_], bound: Bound) -> None:
    """Cosine and max |Δ| against the reference, overall and on the near-flat subset."""
    cos = cosines(e, ref)
    delta = np.abs(_unit(e) - _unit(ref)).max(axis=1)
    for label, mask in (("all", np.ones_like(flat)), ("flat", flat), ("random", ~flat)):
        rep.checks[f"parity_{label}"] = {
            "n": int(mask.sum()),
            "min_cos": float(cos[mask].min()),
            "below_0.999": int((cos[mask] < 0.999).sum()),  # noqa: PLR2004
            "max_abs_delta": float(delta[mask].max()),
        }
    if not cos.min() >= bound.min_cos:
        rep.fail(f"parity: min cos {cos.min():.6f} < {bound.min_cos}")
    if bound.max_abs is not None and delta.max() > bound.max_abs:
        rep.fail(f"parity: max |delta| {delta.max():.2e} > {bound.max_abs}")
    ps, pr = pair_scores(e), pair_scores(ref)
    flips = {str(t): int(((ps > t) != (pr > t)).sum()) for t in THRESHOLDS}
    rep.checks["decision_flips"] = flips
    rep.checks["nearest_reference_pair_to_threshold"] = {str(t): float(np.abs(pr - t).min()) for t in THRESHOLDS}
    if bound.max_abs is not None and any(flips.values()):
        rep.fail(f"decision flips {flips}")


def check_guards(rep: Report, emb: Embedder, x: NDArray[np.float32]) -> None:
    """Non-finite input must be rejected; record what the bare runtime does with it."""
    edge = np.repeat(x[:1], 2, axis=0).copy()
    edge[0, :, 5, 5] = np.nan
    edge[1, :, 5, 5] = np.inf
    try:
        emb.embed(edge)
        rep.fail("guard: non-finite input was accepted")
    except GuardError:
        rep.checks["guard_rejects_nonfinite_input"] = True
    raw = emb.run_unguarded(edge)
    rep.checks["unguarded_runtime_output_finite"] = {
        "nan_pixel": bool(np.isfinite(raw[0]).all()),
        "inf_pixel": bool(np.isfinite(raw[1]).all()),
    }


def check_mutants(rep: Report, emb: Embedder, x: NDArray[np.float32], ref: NDArray[Any], bound: Bound) -> None:
    """BGR input and unnormalized input must fail the bound, or the parity check has no power."""
    mean, std = MEAN[None, :, None, None], STD[None, :, None, None]
    rgb01 = x * std + mean
    for key, xm in (("bgr", (rgb01[:, ::-1] - mean) / std), ("no_normalization", rgb01)):
        c = cosines(emb.embed(np.ascontiguousarray(xm, dtype=np.float32)), ref)
        rep.checks[f"mutant_{key}_min_cos"] = float(c.min())
        if c.min() >= bound.min_cos:
            rep.fail(f"negative control {key} passed the bound: the check has no power")


def verify(
    model: Path,
    runtime: Runtime,
    images: Path,
    *,
    sha256: str | None,
    bound_name: str | None,
    fetch: bool,
    log: Callable[[str], None] = _silent,
) -> Report:
    """Run every check and return the report; ``log`` receives one line as each stage starts."""
    emb_bound = bound_name or ("fp16" if "fp16" in model.name else "fp32")
    rep = Report(model=model.name, runtime=runtime, bound=emb_bound, versions=versions(runtime))
    bound = BOUNDS[emb_bound]
    digest = sha256_file(model)
    rep.checks["sha256"] = digest
    if sha256 and digest != sha256:
        rep.fail(f"sha256 {digest[:16]} != expected {sha256[:16]}")
    try:
        emb = Embedder(model, runtime)
    except RuntimeMismatchError as exc:
        rep.fail(f"runtime: {exc}")
        return rep
    rep.checks["active_provider"] = emb.session.get_providers()[0]
    if runtime == "coreml":
        parts, declined = coreml_partitions(model)
        rep.checks["coreml_partitions"], rep.checks["coreml_declined_ops"] = parts, declined
        if parts != 1 or declined:
            rep.fail(f"coreml: {parts} partitions, declined {declined}; the CPU would run part of the graph")
    x, ref, flat = parity_inputs(images, fetch=fetch, log=log)
    log("warming up on 32 images")
    emb.run_unguarded(x[:32])  # warm-up: engine build and first-run planning
    log(f"embedding {len(x)} images")
    t0 = time.perf_counter()
    try:
        e = emb.embed(x)
    except GuardError as exc:
        rep.fail(f"output guard: {exc}")
        return rep
    rep.checks["ms_per_image"] = round((time.perf_counter() - t0) / len(x) * 1000, 2)
    log(f"embedded at {rep.checks['ms_per_image']} ms per image; comparing with the reference")
    check_parity(rep, e, ref, flat, bound)
    log("checking that non-finite input is rejected")
    check_guards(rep, emb, x)
    log(f"embedding {len(x)} images twice more as negative controls (BGR, no normalization)")
    check_mutants(rep, emb, x, ref, bound)
    return rep


EXAMPLES = """\
  sscd-onnx verify                                  # published model on the runtime auto would pick
  sscd-onnx verify --runtime cuda --report cuda.json
  sscd-onnx verify --model my_export.onnx --runtime cpu
"""


def main(argv: list[str] | None = None) -> int:
    """``sscd-onnx verify``."""
    from sscd_onnx._cli import add_quiet, logger, parser
    from sscd_onnx.api import RUNTIME_CHOICES, open_embedder
    from sscd_onnx.models import MODELS

    ap = parser("sscd-onnx verify", __doc__ or "", EXAMPLES)
    ap.add_argument("--runtime", choices=RUNTIME_CHOICES, default="auto", help="default: %(default)s")
    ap.add_argument("--model", type=Path, help="local ONNX graph; default: the published graph for the runtime")
    ap.add_argument("--images", type=Path, default=user_cache_dir() / "parity", help="parity images by basename")
    ap.add_argument("--no-fetch", action="store_true", help="use the images directory as is")
    ap.add_argument("--sha256", help="expected graph sha256 (implied for the published graphs)")
    ap.add_argument("--bound", choices=sorted(BOUNDS), help="default: fp16 if the file name says so, else fp32")
    ap.add_argument("--report", type=Path, help="also write the JSON report here")
    add_quiet(ap)
    args = ap.parse_args(argv)
    log = logger(args.quiet)
    chosen = open_embedder(args.runtime, args.model, log)
    model, runtime = chosen.model, chosen.runtime
    del chosen
    sha256 = args.sha256 or (None if args.model else MODELS[model.name][1])
    log(f"verifying {model.name} on {runtime} against the float64 reference")
    rep = verify(model, runtime, args.images, sha256=sha256, bound_name=args.bound, fetch=not args.no_fetch, log=log)
    out = {"verdict": "FAIL" if rep.failures else "PASS", **rep.__dict__}
    text = json.dumps(out, indent=1)
    print(text)
    if args.report:
        args.report.write_text(text + "\n")
    log(f"{out['verdict']}: {model.name} on {runtime}" + (f" ({'; '.join(rep.failures)})" if rep.failures else ""))
    return 1 if rep.failures else 0
