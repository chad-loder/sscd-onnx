from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from sscd_onnx import models
from sscd_onnx._version import __version__

NAME = "m.onnx"
GOOD = b"onnx graph bytes\n"
SHA = hashlib.sha256(GOOD).hexdigest()


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(models.ENV_DIR, str(tmp_path))
    monkeypatch.delenv(models.ENV_SOURCE, raising=False)
    monkeypatch.setattr(models, "MODELS", {NAME: (len(GOOD), SHA)})
    return tmp_path


def by_host(bodies: dict[str, bytes | Exception], calls: list[str]) -> Callable[..., None]:
    """A fake haul that serves or fails per host: 'huggingface.co' or 'github.com'."""

    def haul(url: str, client: object, *, dest: Path, **_: object) -> None:
        calls.append(url)
        result = next(v for host, v in bodies.items() if host in url)
        if isinstance(result, Exception):
            raise result
        Path(dest).write_bytes(result)

    return haul


def test_hf_ok(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", by_host({"huggingface.co": GOOD, "github.com": GOOD}, calls))
    assert models.ensure_model(NAME).read_bytes() == GOOD
    assert len(calls) == 1
    assert "huggingface.co" in calls[0]


def test_hf_fails_github_used(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pyhaul import HaulError

    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", by_host({"huggingface.co": HaulError("503"), "github.com": GOOD}, calls))
    assert models.ensure_model(NAME).read_bytes() == GOOD
    assert "huggingface.co" in calls[0]
    assert calls[-1] == f"https://github.com/{models.GITHUB_REPO}/releases/download/v{__version__}/{NAME}"


def test_both_fail_lists_both(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "pyhaul.haul", by_host({"huggingface.co": OSError("dns"), "github.com": ConnectionError("reset")}, [])
    )
    with pytest.raises(models.ModelUnavailableError) as err:
        models.ensure_model(NAME)
    urls = [u for u, _ in err.value.failures]
    assert len(urls) == 2
    assert "huggingface.co" in urls[0]
    assert "github.com" in urls[1]
    assert "dns" in str(err.value)
    assert "reset" in str(err.value)
    assert not (cache / NAME).exists()


def test_hf_hash_mismatch_github_used(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", by_host({"huggingface.co": b"tampered", "github.com": GOOD}, calls))
    assert models.ensure_model(NAME).read_bytes() == GOOD
    assert len(calls) == 2


def test_hash_mismatch_everywhere_leaves_no_file(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pyhaul.haul", by_host({"huggingface.co": b"bad", "github.com": b"worse"}, []))
    with pytest.raises(models.ModelUnavailableError, match="IntegrityError"):
        models.ensure_model(NAME)
    assert not (cache / NAME).exists()


def test_present_file_skips_download(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (cache / NAME).write_bytes(GOOD)
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", by_host({"huggingface.co": GOOD, "github.com": GOOD}, calls))
    assert models.ensure_model(NAME) == cache / NAME
    assert calls == []


@pytest.mark.parametrize(("forced", "host"), [("github", "github.com"), ("HF", "huggingface.co")])
def test_source_override(cache: Path, monkeypatch: pytest.MonkeyPatch, forced: str, host: str) -> None:
    monkeypatch.setenv(models.ENV_SOURCE, forced)
    urls = models.source_urls(NAME)
    assert len(urls) == 1
    assert host in urls[0]


def test_forced_source_failure_does_not_fall_back(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(models.ENV_SOURCE, "hf")
    calls: list[str] = []
    monkeypatch.setattr("pyhaul.haul", by_host({"huggingface.co": OSError("down"), "github.com": GOOD}, calls))
    with pytest.raises(models.ModelUnavailableError):
        models.ensure_model(NAME)
    assert all("huggingface.co" in c for c in calls)


def test_bad_source_override(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(models.ENV_SOURCE, "s3")
    with pytest.raises(ValueError, match=models.ENV_SOURCE):
        models.source_urls(NAME)


def test_unknown_model(cache: Path) -> None:
    with pytest.raises(models.UnknownModelError):
        models.ensure_model("other.onnx")
