"""The parity reference: Meta's original ``sscd_disc_mixup`` arithmetic in float64 on the parity images.

``fetch`` downloads the published reference and parity keys (verification only; inference needs just the ONNX model),
``build`` recomputes the reference from Meta's weights, ``path`` prints where the files are kept.

FP32 implementations differ from each other by more than a converted graph differs from the model: PyTorch's own FP32
CPU path is up to 2.1e-5 (max |Δ| per unit vector) from float64 on near-flat images. A float64 reference measures
each runtime's error rather than the difference between two FP32 implementations.

Output ``reference.npz``: ``keys`` (parity keys, in ``parity/keys.sha256`` order), ``flat`` (near-flat mask), ``emb``
(float64 [N, 512], unit norm) and provenance strings. Entries carry a fixed timestamp, so equal arrays give
equal bytes; across machines and torch builds ``emb`` agrees to within 1e-12, not bit for bit.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sscd_onnx.data import PARITY, data_dir, ensure_all, manifest, user_cache_dir
from sscd_onnx.fetch import fetch_yfcc
from sscd_onnx.hashing import sha256_file
from sscd_onnx.preprocess import preprocess, reference_loader

METHOD = (
    "UpstreamSSCD (GeM clamp(1e-6).pow(3).mean.pow(1/3), F.normalize) in float64 on CPU; "
    "reference_loader (PIL decode, no EXIF transpose, RGB) + preprocess (320x320 PIL bilinear, ImageNet mean/std, "
    "computed in float32)"
)
BATCH = 16
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def parity_keys() -> tuple[list[str], NDArray[np.bool_]]:
    """Parity keys in file order and the near-flat mask."""
    keys = [k for _, k in manifest("parity/keys")]
    flat = {k for _, k in manifest("parity/flat")}
    return keys, np.array([k in flat for k in keys])


def embed_float64(weights: Path, x: NDArray[np.float32]) -> NDArray[np.float64]:
    """Embed preprocessed images with ``UpstreamSSCD`` in float64."""
    import torch

    from sscd_onnx.model import build_upstream

    model = build_upstream(weights).double()
    with torch.inference_mode():
        out = [model(torch.from_numpy(x[i : i + BATCH]).double()).numpy() for i in range(0, len(x), BATCH)]
    return np.concatenate(out).astype(np.float64)


def save_npz(path: Path, arrays: dict[str, NDArray[Any]]) -> None:
    """``np.savez_compressed`` with fixed entry timestamps, so equal arrays give equal bytes."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def build(weights: Path, images: Path, out: Path, *, fetch: bool = True) -> Path:
    """Write ``out/reference.npz`` and return its path."""
    import torch
    import torchvision

    from sscd_onnx.export import check_weights

    check_weights(weights)
    keys, flat = parity_keys()
    if fetch:
        failed = fetch_yfcc("parity/keys", images)
        if failed:
            raise FileNotFoundError(f"could not fetch {len(failed)} parity images, first {failed[0]}")
    x = np.stack([preprocess(reference_loader(images / Path(k).name)) for k in keys])
    emb = embed_float64(weights, x)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "reference.npz"
    save_npz(
        path,
        {
            "keys": np.array(keys),
            "flat": flat,
            "emb": emb,
            "method": np.array(METHOD),
            "torch": np.array(torch.__version__),
            "torchvision": np.array(torchvision.__version__),
            "weights_sha256": np.array(sha256_file(weights)),
            "preprocess": np.array("reference_loader + preprocess"),
        },
    )
    return path


EXAMPLES = """\
  sscd-onnx reference fetch                 # parity keys + float64 reference.npz
  sscd-onnx reference path
  sscd-onnx reference build --out ref/      # needs: pip install 'sscd-onnx[export]'
"""


def main(argv: list[str] | None = None) -> int:
    """``sscd-onnx reference fetch | build | path``."""
    from sscd_onnx._cli import add_quiet, logger, parser
    from sscd_onnx._deps import require

    ap = parser("sscd-onnx reference", __doc__ or "", EXAMPLES)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download and verify the parity keys and the float64 reference")
    b = sub.add_parser("build", help="rebuild the float64 reference from Meta's weights")
    b.add_argument("--out", type=Path, required=True, help="output directory for reference.npz")
    b.add_argument("--weights", type=Path, help="local copy of the upstream weights (hash-checked)")
    b.add_argument("--images", type=Path, default=user_cache_dir() / "parity", help="parity images by basename")
    b.add_argument("--no-fetch", action="store_true", help="use the images directory as is")
    sub.add_parser("path", help="print the directory the reference files are kept in")
    for p in (f, b):
        add_quiet(p)
    args = ap.parse_args(argv)
    log = logger(getattr(args, "quiet", False))
    if args.cmd == "path":
        print(data_dir())
    elif args.cmd == "fetch":
        for path in ensure_all(PARITY, log):
            print(path)
    else:
        for module in ("torch", "torchvision"):
            require(module, "sscd-onnx reference build")
        from sscd_onnx.export import fetch_weights

        weights = args.weights or fetch_weights(user_cache_dir() / "weights", log)
        log("building the float64 reference (a few minutes on CPU)")
        path = build(weights, args.images, args.out, fetch=not args.no_fetch)
        print(f"{sha256_file(path)}  {path}")
    return 0
