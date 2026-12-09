"""Decide whether two images are copies: prints the cosine similarity and a verdict.

Exit code 0 means copy, 1 means not a copy, 2 means an error, so the command scripts directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

from sscd_onnx._cli import add_quiet, logger, parser

EXAMPLES = """\
  sscd-onnx compare original.jpg repost.jpg
  sscd-onnx compare a.png b.png --threshold 0.5 && echo copy
"""


def main(argv: list[str] | None = None) -> int:
    """``sscd-onnx compare``."""
    from sscd_onnx.api import DEFAULT_THRESHOLD, RUNTIME_CHOICES, SSCD, THRESHOLD_DOCS
    from sscd_onnx.preprocess import ImageDecodeError

    ap = parser("sscd-onnx compare", __doc__ or "", EXAMPLES)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"cosine at or above which the pair is a copy (default {DEFAULT_THRESHOLD})",
    )
    ap.add_argument("--runtime", choices=RUNTIME_CHOICES, default="auto", help="default: %(default)s")
    ap.add_argument("--model", type=Path, help="local ONNX graph instead of the published one")
    add_quiet(ap)
    args = ap.parse_args(argv)
    log = logger(args.quiet)
    for p in (args.a, args.b):
        if not p.is_file():
            print(f"error: {p}: no such file", file=sys.stderr)
            return 2
    model = SSCD(args.runtime, args.model, log=log)
    try:
        e = model.embed([args.a, args.b])
    except ImageDecodeError as exc:
        print(f"error: not a decodable image: {exc}", file=sys.stderr)
        return 2
    cos = float(model.similarity(e[0], e[1]))
    threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
    copy = cos >= threshold
    print(f"cosine {cos:.4f}: {'copy' if copy else 'not a copy'} (threshold {threshold})")
    if args.threshold is None:
        log(
            f"The default threshold {DEFAULT_THRESHOLD} is a starting point from the CD10K benchmark; calibrate it on "
            f"labeled pairs from your own images: {THRESHOLD_DOCS}"
        )
    return 0 if copy else 1
