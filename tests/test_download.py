from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from sscd_onnx import data, download

PAYLOAD = b"sscd parity bytes\n"
SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(data.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(data, "FILES", {"parity/x.bin": (len(PAYLOAD), SHA)})
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    return tmp_path


def fake_haul(body: bytes, calls: list[str]) -> Any:
    def haul(url: str, client: object, *, dest: Path, **_: object) -> None:
        calls.append(url)
        Path(dest).write_bytes(body)

    return haul


def test_present_and_correct_is_not_downloaded(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (cache / "parity").mkdir()
    (cache / "parity/x.bin").write_bytes(PAYLOAD)
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", fake_haul(PAYLOAD, calls))
    assert data.ensure("parity/x.bin") == cache / "parity/x.bin"
    assert calls == []


def test_missing_is_downloaded_and_verified(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", fake_haul(PAYLOAD, calls))
    path = data.ensure("parity/x.bin")
    assert path.read_bytes() == PAYLOAD
    assert calls == [data.url("parity/x.bin")]
    assert f"/resolve/{data.DATA_REVISION}/parity/x.bin" in calls[0]


def test_stale_file_is_replaced(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (cache / "parity").mkdir()
    (cache / "parity/x.bin").write_bytes(b"old")
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", fake_haul(PAYLOAD, calls))
    assert data.ensure("parity/x.bin").read_bytes() == PAYLOAD
    assert len(calls) == 1


def test_wrong_hash_raises_and_removes_file(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pyhaul.haul", fake_haul(b"tampered", []))
    with pytest.raises(download.IntegrityError):
        data.ensure("parity/x.bin")
    assert not (cache / "parity/x.bin").exists()


def test_partial_haul_is_retried_then_fails(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pyhaul import PartialHaulError

    calls: list[str] = []

    def haul(url: str, client: object, *, dest: Path, **_: object) -> None:
        calls.append(url)
        raise PartialHaulError("cut")

    monkeypatch.setattr("pyhaul.haul", haul)
    with pytest.raises(download.DownloadError):
        data.ensure("parity/x.bin")
    assert len(calls) == download.DEFAULT_ATTEMPTS


def test_temporary_status_is_retried(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pyhaul import UnexpectedStatusError

    calls: list[str] = []

    def haul(url: str, client: object, *, dest: Path, **_: object) -> None:
        calls.append(url)
        if len(calls) < 3:
            raise UnexpectedStatusError(503, {})
        Path(dest).write_bytes(PAYLOAD)

    monkeypatch.setattr("pyhaul.haul", haul)
    assert data.ensure("parity/x.bin").read_bytes() == PAYLOAD
    assert len(calls) == 3


def test_progress_and_retries_are_logged(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pyhaul import HaulState, PartialHaulError

    monkeypatch.setattr(download, "PROGRESS_EVERY", 0.0)
    calls: list[str] = []
    lines: list[str] = []

    def haul(url: str, client: object, *, dest: Path, on_progress: Any, **_: object) -> None:
        calls.append(url)
        on_progress(HaulState(valid_length=2_000_000, reported_length=4_000_000))
        if len(calls) == 1:
            raise PartialHaulError("cut")
        Path(dest).write_bytes(PAYLOAD)

    monkeypatch.setattr("pyhaul.haul", haul)
    download.download("https://example.invalid/x", cache / "x", sha256=SHA, log=lines.append)
    assert "  2 of 4 MB" in lines
    assert any("attempt 1 of 5 failed" in line and "PartialHaulError: cut" in line for line in lines)


def test_transport_error_is_retried(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib3.exceptions
    from pyhaul.transport import TransportConnectionError

    calls: list[str] = []
    errors = [TransportConnectionError("reset"), urllib3.exceptions.ReadTimeoutError(None, "u", "timed out")]  # type: ignore[arg-type]

    def haul(url: str, client: object, *, dest: Path, **_: object) -> None:
        calls.append(url)
        if errors:
            raise errors.pop()
        Path(dest).write_bytes(PAYLOAD)

    monkeypatch.setattr("pyhaul.haul", haul)
    assert data.ensure("parity/x.bin").read_bytes() == PAYLOAD
    assert len(calls) == 3


def test_permanent_status_fails_at_once(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pyhaul import UnexpectedStatusError

    calls: list[str] = []

    def haul(url: str, client: object, *, dest: Path, **_: object) -> None:
        calls.append(url)
        raise UnexpectedStatusError(404, {})

    monkeypatch.setattr("pyhaul.haul", haul)
    with pytest.raises(download.DownloadError, match="404"):
        data.ensure("parity/x.bin")
    assert len(calls) == 1


def test_unknown_file_is_refused(cache: Path) -> None:
    with pytest.raises(data.UnknownDataFileError):
        data.ensure("../etc/passwd")
