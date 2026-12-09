"""Embed images into SSCD descriptors and write them to a ``.npz`` file.

Output keys: ``names`` (the input paths), ``embeddings`` (float32 [N, 512], unit vectors), ``model_sha256`` and
``runtime``. Files that cannot be decoded are skipped with a warning; the exit code is non-zero only if none could be
embedded.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from sscd_onnx._cli import add_quiet, logger, parser, warn
from sscd_onnx.preprocess import ImageDecodeError, load_image, preprocess, reference_loader
from sscd_onnx.runtime import Embedder

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
CHUNK = 1024
_POOL_MIN = 64

EXAMPLES = """\
  sscd-onnx embed photos/ -o photos.npz
  sscd-onnx embed a.jpg b.png --runtime cpu -o two.npz
  python -c "import numpy as np; z = np.load('photos.npz'); print(z['names'][:3], z['embeddings'].shape)"
"""


def _prep_reference(path: Path) -> NDArray[np.float32] | None:
    try:
        return preprocess(reference_loader(path))
    except ImageDecodeError:
        return None


def _prep_exif(path: Path) -> NDArray[np.float32] | None:
    try:
        return preprocess(load_image(path))
    except ImageDecodeError:
        return None


def list_images(root: Path) -> list[Path]:
    """Image files under ``root``, sorted by relative path."""
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def expand(inputs: Sequence[Path]) -> list[Path]:
    """Files given directly plus the image files found recursively under each directory, in order."""
    out: list[Path] = []
    for p in inputs:
        out += list_images(p) if p.is_dir() else [p]
    return out


def embed_files(
    emb: Embedder,
    files: Sequence[Path],
    *,
    exif: bool = True,
    workers: int = 8,
    log: Callable[[str], None] | None = None,
) -> tuple[list[int], NDArray[np.float32], list[int]]:
    """(kept indices, embeddings, dropped indices). Decodes in a process pool for large inputs, embeds in chunks."""
    prep: Callable[[Path], NDArray[np.float32] | None] = _prep_exif if exif else _prep_reference
    kept: list[int] = []
    dropped: list[int] = []
    out: list[NDArray[np.float32]] = []
    Image.init()
    pool = ProcessPoolExecutor(workers) if workers > 1 and len(files) >= _POOL_MIN else None
    try:
        for c0 in range(0, len(files), CHUNK):
            chunk = files[c0 : c0 + CHUNK]
            xs = pool.map(prep, chunk, chunksize=32) if pool else map(prep, chunk)
            arrays: list[NDArray[np.float32]] = []
            for i, x in enumerate(xs):
                (dropped if x is None else kept).append(c0 + i)
                if x is not None:
                    arrays.append(x)
            if arrays:
                out.append(emb.embed(np.stack(arrays)))
            if log:
                log(f"embedded {len(kept)}/{len(files)}")
    finally:
        if pool:
            pool.shutdown()
    return kept, np.concatenate(out) if out else np.empty((0, 512), np.float32), dropped


def main(argv: list[str] | None = None) -> int:
    """``sscd-onnx embed``."""
    from sscd_onnx.api import RUNTIME_CHOICES, open_embedder
    from sscd_onnx.hashing import sha256_file

    ap = parser("sscd-onnx embed", __doc__ or "", EXAMPLES)
    ap.add_argument("inputs", type=Path, nargs="+", metavar="IMAGE_OR_DIR", help="image files or directories")
    ap.add_argument("-o", "--out", type=Path, default=Path("embeddings.npz"), help="output .npz (default: %(default)s)")
    ap.add_argument("--runtime", choices=RUNTIME_CHOICES, default="auto", help="default: %(default)s")
    ap.add_argument("--model", type=Path, help="local ONNX graph instead of the published one")
    ap.add_argument("--no-exif", action="store_true", help="ignore EXIF orientation, as SSCD's own loader does")
    ap.add_argument("--workers", type=int, default=8, help="decode processes (default: %(default)s)")
    add_quiet(ap)
    args = ap.parse_args(argv)
    log = logger(args.quiet)
    missing = [p for p in args.inputs if not p.exists()]
    for p in missing:
        warn(f"{p}: no such file or directory")
    files = expand([p for p in args.inputs if p.exists()])
    if not files:
        warn("no image files found")
        return 1
    emb = open_embedder(args.runtime, args.model, log)
    kept, e, dropped = embed_files(emb, files, exif=not args.no_exif, workers=args.workers, log=log)
    for i in dropped:
        warn(f"{files[i]}: not a decodable image, skipped")
    if not kept:
        return 1
    np.savez(
        args.out,
        names=np.array([str(files[i]) for i in kept]),
        embeddings=e,
        model_sha256=np.array(sha256_file(emb.model)),
        runtime=np.array(emb.runtime),
    )
    log(f"wrote {len(kept)} embeddings to {args.out}" + (f" ({len(dropped)} skipped)" if dropped else ""))
    print(args.out)
    return 0
