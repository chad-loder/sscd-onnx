"""Hash-checked, resumable downloads through pyhaul, shared by the data cache, ``fetch`` and ``export``."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from sscd_onnx.hashing import sha256_file

if TYPE_CHECKING:
    import urllib3
    from pyhaul import HaulState

PROGRESS_EVERY = 5.0  # seconds between progress lines for one download
USER_AGENT = "sscd-onnx"
DEFAULT_ATTEMPTS = 5
CONNECT_TIMEOUT = 15.0  # seconds
READ_TIMEOUT = 60.0  # seconds without a byte from the server
MAX_SERVER_WAIT = 300.0  # seconds; a longer Retry-After fails the download instead

_pool_lock = threading.Lock()
_pool: urllib3.PoolManager | None = None


class DownloadError(RuntimeError):
    """A download did not complete."""


class IntegrityError(DownloadError):
    """A file's size or SHA-256 does not match the expected value; the file has been removed."""


def matches(path: Path, sha256: str, size: int | None = None) -> bool:
    """True if ``path`` is a file with the given size (when known) and SHA-256."""
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    return sha256_file(path) == sha256


def _client() -> urllib3.PoolManager:
    global _pool  # noqa: PLW0603
    import urllib3

    with _pool_lock:
        if _pool is None:
            # Without a read timeout a server that stops sending holds the download open forever.
            _pool = urllib3.PoolManager(
                headers={"User-Agent": USER_AGENT},
                retries=urllib3.Retry(3, redirect=5),
                timeout=urllib3.Timeout(connect=CONNECT_TIMEOUT, read=READ_TIMEOUT),
            )
        return _pool


def _progress(log: Callable[[str], None], size: int | None) -> Callable[[HaulState], None]:
    """A pyhaul progress callback that logs the bytes received, at most once every ``PROGRESS_EVERY`` seconds."""
    logged = time.monotonic()

    def report(state: HaulState) -> None:
        nonlocal logged
        now = time.monotonic()
        if now - logged < PROGRESS_EVERY:
            return
        logged = now
        total = state.reported_length or size
        log(f"  {state.valid_length / 1e6:.0f}" + (f" of {total / 1e6:.0f}" if total else "") + " MB")

    return report


def download(
    url: str,
    dest: Path,
    *,
    sha256: str,
    size: int | None = None,
    attempts: int = DEFAULT_ATTEMPTS,
    log: Callable[[str], None] | None = None,
) -> bool:
    """Make ``dest`` a verified copy of ``url``; True if it was downloaded, False if a matching file was already there.

    Interrupted transfers resume from pyhaul's ``.part`` file on the next attempt. An attempt that received nothing
    backs off before the next; a temporary status such as 429 or 503 waits for the server's ``Retry-After``.

    Raises:
        DownloadError: still incomplete after ``attempts`` tries, or the server refused with a permanent status.
        IntegrityError: the completed file has the wrong size or SHA-256.
    """
    import urllib3.exceptions
    from pyhaul import HaulState, PartialHaulError, UnexpectedStatusError, haul
    from pyhaul.transport import TransportError

    if matches(dest, sha256, size):
        return False
    dest.unlink(missing_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"downloading {url}" + (f" ({size / 1e6:.0f} MB)" if size else "") + f" to {dest}")
    last: Exception | None = None
    state = HaulState()
    for attempt in range(1, attempts + 1):
        state.bytes_read = 0
        try:
            haul(url, _client(), dest=dest, state=state, on_progress=_progress(log, size) if log else None)
            break
        except (PartialHaulError, TransportError, urllib3.exceptions.HTTPError) as exc:
            # A cut stream, a timeout or a reset. If bytes arrived the connection works, so retry at once.
            last = exc
            pause = 0.0 if state.bytes_read else min(2.0**attempt, 30.0)
        except UnexpectedStatusError as exc:
            # 429, 503 and the like: wait as long as the server asks, or back off.
            asked = exc.retry_after_seconds
            pause = asked if asked is not None else min(2.0**attempt, 60.0)
            if not exc.is_transient or pause > MAX_SERVER_WAIT:
                raise DownloadError(f"{url}: {exc}") from exc
            last = exc
        if attempt < attempts:
            if log:
                log(
                    f"  attempt {attempt} of {attempts} failed with {state.valid_length:,} bytes saved "
                    f"({type(last).__name__}: {last}); retrying {url} in {pause:.0f} s"
                )
            time.sleep(pause)
    else:
        raise DownloadError(f"{url}: incomplete after {attempts} attempts: {last}")
    if not matches(dest, sha256, size):
        got_size = dest.stat().st_size
        got = sha256_file(dest)
        dest.unlink()
        raise IntegrityError(f"{url}: got {got_size} bytes sha256 {got}, expected {size} bytes sha256 {sha256}")
    return True
