"""Export the SSCD ONNX graphs from Meta's published weights.

Writes ``sscd_disc_mixup_fp32.onnx`` (dynamic batch), ``sscd_disc_mixup_fp32_b8.onnx`` (fixed batch 8, for the
CoreML EP) and, with ``--fp16``, ``experimental/sscd_disc_mixup_fp16_b8.onnx``, plus ``SHA256SUMS``. The output is
byte-reproducible on Apple silicon with the pinned torch, torchvision, onnx and onnxruntime versions; other platforms
fold weights with different arithmetic and give different bytes.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from pathlib import Path

from sscd_onnx.data import user_cache_dir
from sscd_onnx.download import download
from sscd_onnx.hashing import sha256_file, write_sums
from sscd_onnx.preprocess import EMBED_SIZE, INPUT_SIZE

WEIGHTS_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchvision.pt"
WEIGHTS_SHA256 = "e8495acfd6d6b3a17e0dac3bfd5be087fd3840bd0c9fbb90abb5c6b5095086a3"
UPSTREAM_COMMIT = "9590266"
OPSET = 17
FIXED_BATCH = 8
FP32 = "sscd_disc_mixup_fp32.onnx"
FP32_B8 = "sscd_disc_mixup_fp32_b8.onnx"
FP16_B8 = "experimental/sscd_disc_mixup_fp16_b8.onnx"

METADATA = {
    "source_weights_url": WEIGHTS_URL,
    "source_weights_sha256": WEIGHTS_SHA256,
    "upstream": f"https://github.com/facebookresearch/sscd-copy-detection@{UPSTREAM_COMMIT}",
    "license": "MIT; Copyright (c) Meta Platforms, Inc. and affiliates (weights and code)",
    "preprocessing": (
        "PIL decode, EXIF transpose, RGB, resize to 320x320 PIL bilinear, scale to [0,1], "
        "normalize mean (0.485,0.456,0.406) std (0.229,0.224,0.225), NCHW float32"
    ),
    "output": f"{EMBED_SIZE}-d L2-normalized descriptor; compare with cosine similarity (dot product)",
    "modifications": "scale-safe GeM and L2 normalization, CoreML-EP op rewrites; same weights",
}


class WeightsHashError(RuntimeError):
    """Downloaded or supplied weights do not match ``WEIGHTS_SHA256``."""


def fetch_weights(cache: Path, log: Callable[[str], None] | None = None) -> Path:
    """Return the upstream weights in ``cache``, downloading them unless a copy with the right SHA-256 is there.

    Raises:
        sscd_onnx.download.IntegrityError: the download does not match ``WEIGHTS_SHA256``.
    """
    path = cache / Path(WEIGHTS_URL).name
    download(WEIGHTS_URL, path, sha256=WEIGHTS_SHA256, log=log)
    return path


def check_weights(weights: Path) -> None:
    """Raise ``WeightsHashError`` unless ``weights`` are the published ``sscd_disc_mixup`` weights."""
    if sha256_file(weights) != WEIGHTS_SHA256:
        raise WeightsHashError(f"{weights}: not the published sscd_disc_mixup weights")


def _stamp(path: Path, extra: dict[str, str]) -> None:
    import onnx

    m = onnx.load(str(path))
    onnx.helper.set_model_props(m, METADATA | extra)
    m.doc_string = "SSCD sscd_disc_mixup copy-detection descriptor (ONNX export)"
    onnx.save(m, str(path))


def export(out: Path, weights: Path, *, fp16: bool = False) -> dict[str, str]:
    """Export the graphs into ``out``; returns {relative path: sha256} and writes ``out/SHA256SUMS``."""
    import onnx
    import torch
    from onnxruntime.transformers.float16 import convert_float_to_float16

    from sscd_onnx.model import build

    check_weights(weights)
    model = build(weights)
    out.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(FIXED_BATCH, 3, INPUT_SIZE, INPUT_SIZE)
    with warnings.catch_warnings():
        # The TorchScript-based exporter is deprecated; it is the one whose output is pinned by SHA256SUMS.
        warnings.simplefilter("ignore", DeprecationWarning)
        for name, axes in ((FP32, {"image": {0: "batch"}, "embedding": {0: "batch"}}), (FP32_B8, None)):
            torch.onnx.export(
                model,
                (dummy,),
                str(out / name),
                opset_version=OPSET,
                input_names=["image"],
                output_names=["embedding"],
                dynamic_axes=axes,
                dynamo=False,
            )
    _stamp(out / FP32, {"batch": "dynamic", "precision": "fp32"})
    _stamp(out / FP32_B8, {"batch": str(FIXED_BATCH), "precision": "fp32"})
    names = [FP32, FP32_B8]
    if fp16:
        (out / FP16_B8).parent.mkdir(parents=True, exist_ok=True)
        m16 = convert_float_to_float16(onnx.load(str(out / FP32_B8)), keep_io_types=False)
        onnx.helper.set_model_props(m16, METADATA | {"batch": str(FIXED_BATCH), "precision": "fp16 (experimental)"})
        onnx.save(m16, str(out / FP16_B8))
        names.append(FP16_B8)
    sums = {n: sha256_file(out / n) for n in names}
    write_sums(out / "SHA256SUMS", sums)
    return sums


EXAMPLES = """\
  pip install 'sscd-onnx[export]'
  sscd-onnx export out/                 # downloads Meta's weights, writes the graphs and SHA256SUMS
  sscd-onnx export out/ --fp16 --weights sscd_disc_mixup.torchvision.pt
"""


def main(argv: list[str] | None = None) -> int:
    """``sscd-onnx export``: fetch the weights and export the graphs."""
    from sscd_onnx._cli import add_quiet, logger, parser
    from sscd_onnx._deps import require

    ap = parser("sscd-onnx export", __doc__ or "", EXAMPLES)
    ap.add_argument("out", type=Path, help="output directory")
    ap.add_argument("--weights", type=Path, help="local copy of the upstream weights (hash-checked)")
    ap.add_argument("--cache", type=Path, default=user_cache_dir() / "weights", help="weights download cache")
    ap.add_argument("--fp16", action="store_true", help="also write the experimental FP16 graph")
    add_quiet(ap)
    args = ap.parse_args(argv)
    for module in ("torch", "torchvision", "onnx", "onnxruntime"):
        require(module, "sscd-onnx export")
    log = logger(args.quiet)
    weights = args.weights or fetch_weights(args.cache, log)
    log(f"exporting into {args.out}")
    print(json.dumps(export(args.out, weights, fp16=args.fp16), indent=1))
    return 0
