"""CD10K strong-subset mAP as SSCD's ``copydays_eval.py`` computes it, with the FAISS codecs in numpy.

Codecs (FAISS ``index_factory`` strings used by SSCD):
  Flat      raw descriptors, exact L2 search
  PCA512    "PCA512,L2norm,Flat": center on the whitening mean, rotate onto the covariance eigenvectors, L2-normalize
  PCAW512   "PCAW512,L2norm,Flat": the same with each component scaled by eigenvalue^-0.5

Database: the 157 Copydays originals, then the distractors. Queries: the originals, then the 229 strong copies.
k = 100. Positives for a strong query are the originals sharing its 4-character file-name prefix.

``sscd-onnx eval cd10k`` downloads the lists and images it needs (hash-checked, cached), embeds them with SSCD's own
loader (no EXIF orientation) and prints one JSON line per codec.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from sscd_onnx._upstream import score_ap_from_ranks_1

if TYPE_CHECKING:
    from sscd_onnx.runtime import Embedder

K = 100
N_ORIGINAL = 157
N_STRONG = 229
CODECS = ("Flat", "PCA512", "PCAW512")

Codec = Callable[[NDArray[Any]], NDArray[np.float32]]


def load(path: Path) -> tuple[NDArray[np.str_], NDArray[np.float32]]:
    """(names, embeddings) from an ``embed`` output."""
    z = np.load(path)
    return z["names"], z["embeddings"].astype(np.float32)


def codec(kind: str, train: NDArray[Any] | None) -> Codec:
    """The descriptor transform for ``kind``, fitted on ``train`` (whitening embeddings) for PCA codecs."""
    if kind == "Flat":
        return lambda x: np.asarray(x, dtype=np.float32)
    if train is None:
        raise ValueError(f"{kind} needs whitening embeddings")
    mu = train.mean(0, dtype=np.float64)
    xc = train.astype(np.float64) - mu
    vals, vecs = np.linalg.eigh(xc.T @ xc / len(train))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if kind == "PCAW512" and (vals <= 0).any():
        raise ValueError("whitening covariance is singular; PCAW would divide by zero")
    a = vecs * (vals**-0.5 if kind == "PCAW512" else np.ones_like(vals))

    def apply(x: NDArray[Any]) -> NDArray[np.float32]:
        y = (x.astype(np.float64) - mu) @ a
        return np.asarray(y / np.linalg.norm(y, axis=1, keepdims=True), dtype=np.float32)

    return apply


def search(q: NDArray[Any], db: NDArray[Any], k: int = K) -> NDArray[np.intp]:
    """Indices of the ``k`` nearest database rows by L2 distance, ties broken by index."""
    d = (q**2).sum(1)[:, None] - 2 * q @ db.T + (db**2).sum(1)[None, :]
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def copydays_order(names: NDArray[np.str_]) -> tuple[list[str], list[str]]:
    """Sorted original and strong file names; ``names`` must list the 157 originals first."""
    originals = sorted(str(n).split("/")[1] for n in names if str(n).startswith("original/"))
    strongs = sorted(str(n).split("/")[1] for n in names if str(n).startswith("strong/"))
    if len(originals) != N_ORIGINAL or len(strongs) != N_STRONG:
        raise ValueError(f"expected {N_ORIGINAL} originals and {N_STRONG} strong, got {len(originals)}/{len(strongs)}")
    return originals, strongs


def strong_map(names: NDArray[np.str_], ids: NDArray[np.intp]) -> dict[str, float]:
    """Original-block and strong-block mAP for search results ``ids`` over all 386 queries."""
    originals, strongs = copydays_order(names)
    res = {}
    j0 = 0
    for block, size in (("original", N_ORIGINAL), ("strong", N_STRONG)):
        if block == "original":
            positives = [[i] for i in range(size)]
        else:
            positives = [[j for j, b in enumerate(originals) if b[:4] == q[:4]] for q in strongs]
        s = sum(
            score_ap_from_ranks_1([r for r, b in enumerate(line) if b in positives[qn]], len(positives[qn]))
            for qn, line in enumerate(ids[j0 : j0 + size])
        )
        res[f"{block} mAP"] = s / size
        j0 += size
    return res


def evaluate(
    copydays: tuple[NDArray[np.str_], NDArray[np.float32]],
    distractors: NDArray[np.float32] | None,
    whitening: NDArray[np.float32] | None,
    kind: str,
) -> dict[str, float]:
    """MAP for one codec; ``copydays`` must be ordered originals first, then strong, each sorted by name."""
    names, e = copydays
    if not all(str(n).startswith("original/") for n in names[:N_ORIGINAL]):
        raise ValueError("Copydays embeddings must list the originals first")
    f = codec(kind, whitening)
    db = e[:N_ORIGINAL] if distractors is None else np.concatenate([e[:N_ORIGINAL], distractors])
    return strong_map(names, search(f(e), f(db)))


EXAMPLES = """\
  sscd-onnx eval cd10k                          # Copydays + distractor draw 1 + whitening, auto runtime
  sscd-onnx eval cd10k --draws 1,2,3 --runtime cpu
  sscd-onnx eval cd10k --no-whitening           # Flat codec only; skips the 20,000 whitening images
"""


def embed_set(
    emb: Embedder, name: str, files: list[Path], names: list[str], *, cache: Path, log: Callable[[str], None]
) -> tuple[NDArray[np.str_], NDArray[np.float32]]:
    """Embed one image set without EXIF (SSCD's loader), cached per set and model hash; dropped files are logged."""
    from sscd_onnx.embed import embed_files
    from sscd_onnx.hashing import sha256_file

    path = cache / f"{name}_{sha256_file(emb.model)[:12]}_{emb.runtime}.npz"
    if path.is_file():
        return load(path)
    log(f"embedding {name}: {len(files)} images")
    kept, e, dropped = embed_files(emb, files, exif=False, log=log)
    for i in dropped:
        log(f"{name}: dropped undecodable {names[i]}")
    out = (np.array([names[i] for i in kept]), e)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=out[0], embeddings=e)
    return out


def main(argv: list[str] | None = None) -> int:
    """``sscd-onnx eval cd10k``."""
    from sscd_onnx._cli import add_quiet, logger, parser
    from sscd_onnx.api import RUNTIME_CHOICES, open_embedder
    from sscd_onnx.data import user_cache_dir
    from sscd_onnx.fetch import fetch_copydays, fetch_yfcc

    ap = parser("sscd-onnx eval", __doc__ or "", EXAMPLES)
    sub = ap.add_subparsers(dest="benchmark", required=True)
    c = sub.add_parser(
        "cd10k",
        help="Copydays strong subset with YFCC100M distractors",
        epilog="examples:\n" + EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    c.add_argument("--draws", default="1", help="distractor draws, comma-separated from 1,2,3 (default: %(default)s)")
    c.add_argument("--no-whitening", action="store_true", help="Flat codec only")
    c.add_argument("--runtime", choices=RUNTIME_CHOICES, default="auto", help="default: %(default)s")
    c.add_argument("--model", type=Path, help="local ONNX graph instead of the published one")
    c.add_argument("--images", type=Path, default=user_cache_dir() / "cd10k", help="image and embedding cache")
    add_quiet(c)
    args = ap.parse_args(argv)
    log = logger(args.quiet)
    root: Path = args.images
    draws = [f"distractors{d.strip()}" for d in args.draws.split(",") if d.strip()]
    sets = draws if args.no_whitening else ["whitening", *draws]

    log("fetching Copydays")
    fetch_copydays(root / "copydays")
    for s in sets:
        log(f"fetching {s}")
        failed = fetch_yfcc(f"cd10k/{s}", root / s)
        for key in failed:
            log(f"{s}: could not fetch {key}")
    emb = open_embedder(args.runtime, args.model, log)
    cache = root / "embeddings"
    cd_files = [
        root / "copydays" / b / n
        for b in ("original", "strong")
        for n in sorted(p.name for p in (root / "copydays" / b).glob("*.jpg"))
    ]
    cd = embed_set(emb, "copydays", cd_files, [f"{f.parent.name}/{f.name}" for f in cd_files], cache=cache, log=log)
    embedded = {}
    for s in sets:
        files = sorted((root / s).glob("*.jpg"))
        embedded[s] = embed_set(emb, s, files, [f.name for f in files], cache=cache, log=log)[1]
    dis = np.concatenate([embedded[d] for d in draws]) if draws else None
    white = None if args.no_whitening else embedded["whitening"]
    for kind in CODECS:
        if kind != "Flat" and white is None:
            continue
        r = evaluate(cd, dis, white, kind)
        print(
            json.dumps(
                {
                    "codec": kind,
                    "runtime": emb.runtime,
                    "distractors": 0 if dis is None else len(dis),
                    "strong_mAP": round(r["strong mAP"] * 100, 2),
                    "original_mAP": round(r["original mAP"] * 100, 2),
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
