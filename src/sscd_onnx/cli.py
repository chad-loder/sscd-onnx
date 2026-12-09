"""``sscd-onnx`` command line.

Common: ``embed``, ``compare``, ``verify``. Advanced: ``reference``, ``export``, ``eval``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

COMMON: dict[str, tuple[str, str]] = {
    "embed": ("sscd_onnx.embed", "embed images or directories into a .npz of descriptors"),
    "compare": ("sscd_onnx.compare", "are two images copies? prints the cosine; exit 0 copy, 1 not"),
    "verify": ("sscd_onnx.verify", "check this machine's runtime against the float64 reference"),
}
ADVANCED: dict[str, tuple[str, str]] = {
    "reference": ("sscd_onnx.reference", "fetch, build or locate the float64 parity reference"),
    "export": ("sscd_onnx.export", "export the ONNX graphs from Meta's weights"),
    "eval": ("sscd_onnx.eval_cd10k", "benchmarks: `eval cd10k` (Copydays strong subset mAP)"),
}
COMMANDS = COMMON | ADVANCED

USAGE = """\
usage: sscd-onnx COMMAND [options]      (sscd-onnx COMMAND --help for details and examples)

SSCD copy-detection descriptors with ONNX Runtime. Inference needs only the ONNX model, which is downloaded and
cached on first use.

commands:
{common}

advanced:
{advanced}

examples:
  sscd-onnx embed photos/ -o photos.npz
  sscd-onnx compare original.jpg repost.jpg
  sscd-onnx verify
"""


def usage() -> str:
    """The top-level help text."""

    def rows(cmds: dict[str, tuple[str, str]]) -> str:
        return "\n".join(f"  {name:<11}{text}" for name, (_, text) in cmds.items())

    return USAGE.format(common=rows(COMMON), advanced=rows(ADVANCED))


def main(argv: list[str] | None = None) -> int:
    """Dispatch to a subcommand's ``main``; known failures print one ``error:`` line and exit 2."""
    from sscd_onnx._deps import MissingDependencyError
    from sscd_onnx.download import DownloadError
    from sscd_onnx.runtime import GuardError, RuntimeMismatchError

    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        if argv and argv[0] in ("-V", "--version"):
            from sscd_onnx import __version__

            print(__version__)
            return 0
        help_asked = bool(argv) and argv[0] in ("-h", "--help")
        print(usage(), file=sys.stdout if help_asked else sys.stderr, end="")
        if argv and not help_asked:
            print(f"\nerror: unknown command {argv[0]!r}", file=sys.stderr)
        return 0 if help_asked else 2
    module = __import__(COMMANDS[argv[0]][0], fromlist=["main"])
    entry: Callable[[list[str]], int] = module.main
    try:
        return entry(argv[1:])
    except (MissingDependencyError, RuntimeMismatchError, DownloadError, GuardError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
