"""Shared command-line plumbing: parsers with examples, ``--quiet``, progress on stderr."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable


def parser(prog: str, description: str, examples: str) -> argparse.ArgumentParser:
    """An ``ArgumentParser`` whose help ends with usage examples."""
    return argparse.ArgumentParser(
        prog=prog,
        description=description,
        epilog="examples:\n" + examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def add_quiet(ap: argparse.ArgumentParser) -> None:
    """Add ``-q/--quiet``: no progress messages on stderr."""
    ap.add_argument("-q", "--quiet", action="store_true", help="no progress messages on stderr")


def logger(quiet: bool) -> Callable[[str], None]:  # noqa: FBT001
    """Progress printer to stderr, or a no-op when ``quiet``."""
    if quiet:
        return lambda _msg: None
    return lambda msg: print(msg, file=sys.stderr, flush=True)


def warn(msg: str) -> None:
    """A warning on stderr, shown even with ``--quiet``."""
    print(f"warning: {msg}", file=sys.stderr, flush=True)
