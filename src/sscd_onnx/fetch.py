"""Download the public evaluation images by key and SHA-256.

Sources: YFCC100M images from the public ``multimedia-commons`` S3 bucket (whitening, distractor and parity sets) and
the Copydays archives from the VISSL mirror. Nothing here is redistributed by this package; only keys and hashes are
published, in the dataset repo.
"""

from __future__ import annotations

import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sscd_onnx.data import manifest
from sscd_onnx.download import DownloadError, download

YFCC_BASE = "https://multimedia-commons.s3.amazonaws.com/"
COPYDAYS_BASE = "https://dl.fbaipublicfiles.com/vissl/datasets/"
CD10K_SETS = ("whitening", "distractors1", "distractors2", "distractors3")
RETRY_PAUSES = (2.0, 10.0, 30.0)  # seconds before each extra pass over failed images


def fetch_yfcc(name: str, dest: Path, jobs: int = 16) -> list[str]:
    """Fetch every image in manifest ``name`` into ``dest/<basename>``; returns the keys that failed."""
    from pyhaul import HaulError

    rows = manifest(name)

    def one(row: tuple[str, str]) -> str | None:
        digest, key = row
        try:
            download(YFCC_BASE + key, dest / Path(key).name, sha256=digest)
        except (DownloadError, HaulError, OSError):
            return key
        return None

    with ThreadPoolExecutor(jobs) as pool:
        failed = {k for k in pool.map(one, rows) if k}
    # The bucket answers a few requests with 503 under load; slower passes, one image at a time, recover them.
    for pause in RETRY_PAUSES:
        if not failed:
            break
        time.sleep(pause)
        failed = {key for digest, key in rows if key in failed and one((digest, key))}
    return [key for _, key in rows if key in failed]


def fetch_copydays(dest: Path) -> None:
    """Fetch and unpack Copydays into ``dest/original`` and ``dest/strong``."""
    for digest, name in manifest("copydays"):
        archive = dest / name
        download(COPYDAYS_BASE + name, archive, sha256=digest)
        target = dest / ("original" if "original" in name else "strong")
        target.mkdir(parents=True, exist_ok=True)
        # filter="data" rejects absolute paths, ".." members and links; the archive is sha256-checked first.
        with tempfile.TemporaryDirectory(dir=dest) as tmp, tarfile.open(archive) as tar:  # nosemgrep
            tar.extractall(tmp, filter="data")
            for jpg in Path(tmp).rglob("*.jpg"):
                jpg.replace(target / jpg.name)
