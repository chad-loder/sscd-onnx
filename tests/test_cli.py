from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from sscd_onnx import api, cli
from sscd_onnx.runtime import RuntimeMismatchError, auto_candidates

pytest.importorskip("onnxruntime")


def write_image(path: Path, color: tuple[int, int, int], *, noise: int = 0) -> Path:
    rng = np.random.default_rng(sum(color))
    arr = np.full((64, 48, 3), color, np.int16) + rng.integers(-noise, noise + 1, (64, 48, 3))
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)
    return path


# --- runtime auto selection ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("available", "platform", "expected"),
    [
        (["CoreMLExecutionProvider", "CPUExecutionProvider"], "darwin", ["coreml", "cpu"]),
        (["CoreMLExecutionProvider", "CPUExecutionProvider"], "linux", ["cpu"]),
        (
            ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
            "linux",
            ["trt-fp32", "cuda", "cpu"],
        ),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], "linux", ["cuda", "cpu"]),
        (["CPUExecutionProvider"], "win32", ["cpu"]),
    ],
)
def test_auto_candidates(
    available: list[str], platform: str, expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    assert auto_candidates(available, platform) == expected


def test_auto_skips_tensorrt_when_tf32_forced_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    assert auto_candidates(["TensorrtExecutionProvider", "CUDAExecutionProvider"], "linux") == ["cuda", "cpu"]


class FakeEmbedder:
    def __init__(self, model: Path, runtime: str, fail: set[str]) -> None:
        if runtime in fail:
            raise RuntimeMismatchError(f"{runtime} unavailable")
        self.model, self.runtime = Path(model), runtime


def fake_ort(providers: list[str]) -> Any:
    return SimpleNamespace(get_available_providers=lambda: providers)


def test_auto_falls_back_in_order_and_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(api, "require", lambda *_: fake_ort(["TensorrtExecutionProvider", "CUDAExecutionProvider"]))
    monkeypatch.setattr(api, "Embedder", lambda m, r: FakeEmbedder(m, r, {"trt-fp32"}))
    logs: list[str] = []
    emb = api.open_embedder("auto", tmp_path / "m.onnx", logs.append)
    assert emb.runtime == "cuda"
    assert "using cuda" in logs[-1]
    assert any("trt-fp32" in line for line in logs)
    # auto sets the TF32 override before trying TensorRT
    import os

    assert os.environ["NVIDIA_TF32_OVERRIDE"] == "0"


def test_auto_picks_coreml_with_fixed_batch_graph_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(api, "require", lambda *_: fake_ort(["CoreMLExecutionProvider", "CPUExecutionProvider"]))
    monkeypatch.setattr(api, "Embedder", lambda m, r: FakeEmbedder(m, r, set()))
    monkeypatch.setattr(api, "ensure_model", lambda name, _log=None: Path("/models") / name)
    emb = api.open_embedder("auto")
    assert emb.runtime == "coreml"
    assert emb.model.name == "sscd_disc_mixup_fp32_b8.onnx"


def test_explicit_runtime_never_falls_back(dynamic_model: Path) -> None:
    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        pytest.skip("CUDA is available here")
    with pytest.raises(RuntimeMismatchError, match="CUDAExecutionProvider"):
        api.open_embedder("cuda", dynamic_model)


def test_embed_empty_list_and_more_than_one_batch(dynamic_model: Path, tmp_path: Path) -> None:
    model = api.SSCD("cpu", dynamic_model)
    assert model.embed([]).shape == (0, 512)
    model.embedder.chunk = 2
    paths = [write_image(tmp_path / f"{i}.png", (40 * i, 30, 200 - 40 * i), noise=8) for i in range(5)]
    got = model.embed(paths)
    assert got.shape == (5, 512)
    np.testing.assert_allclose(got[4], model.embed(paths[4])[0], atol=1e-5)


def test_is_copy_rejects_stacks(dynamic_model: Path) -> None:
    model = api.SSCD("cpu", dynamic_model)
    v = np.zeros((2, 512), np.float32)
    with pytest.raises(ValueError, match="single vectors"):
        model.is_copy(v, v)


# --- compare --------------------------------------------------------------------------------------------------------


def test_compare_exit_codes(dynamic_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = write_image(tmp_path / "a.png", (200, 30, 30))
    a2 = write_image(tmp_path / "a2.png", (200, 30, 30))
    b = write_image(tmp_path / "b.png", (20, 40, 220))
    base = ["--model", str(dynamic_model), "--runtime", "cpu", "-q"]
    assert cli.main(["compare", str(a), str(a2), *base]) == 0
    assert "copy" in capsys.readouterr().out
    assert cli.main(["compare", str(a), str(b), *base, "--threshold", "0.9999"]) == 1
    assert "not a copy" in capsys.readouterr().out
    assert cli.main(["compare", str(a), str(tmp_path / "missing.png"), *base]) == 2


def test_compare_explains_default_threshold(
    dynamic_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_image(tmp_path / "a.png", (200, 30, 30))
    cli.main(["compare", str(a), str(a), "--model", str(dynamic_model), "--runtime", "cpu"])
    err = capsys.readouterr().err
    assert "calibrate" in err
    assert "#choose-a-threshold" in err


# --- embed ----------------------------------------------------------------------------------------------------------


def test_embed_directory_skips_corrupt_file(
    dynamic_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = tmp_path / "imgs"
    (d / "sub").mkdir(parents=True)
    write_image(d / "a.png", (10, 200, 10))
    write_image(d / "sub" / "b.jpg", (200, 200, 10), noise=20)
    (d / "broken.jpg").write_bytes(b"not a jpeg")
    out = tmp_path / "out.npz"
    rc = cli.main(["embed", str(d), "-o", str(out), "--model", str(dynamic_model), "--runtime", "cpu", "-q"])
    assert rc == 0
    z = np.load(out)
    assert sorted(Path(str(n)).name for n in z["names"]) == ["a.png", "b.jpg"]
    assert z["embeddings"].shape == (2, 512)
    assert z["embeddings"].dtype == np.float32
    assert str(z["runtime"]) == "cpu"
    assert len(str(z["model_sha256"])) == 64
    assert "broken.jpg" in capsys.readouterr().err


def test_embed_fails_only_when_nothing_embeds(dynamic_model: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    rc = cli.main(["embed", str(bad), "-o", str(tmp_path / "o.npz"), "--model", str(dynamic_model), "--runtime", "cpu"])
    assert rc == 1
    assert not (tmp_path / "o.npz").exists()


# --- errors and help ------------------------------------------------------------------------------------------------


def test_missing_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name.split(".", maxsplit=1)[0] == "torch":
            raise ImportError(name)
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    assert cli.main(["export", str(tmp_path / "out")]) == 2
    assert "pip install 'sscd-onnx[export]'" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["embed", "compare", "verify", "reference", "export", "eval"])
def test_every_command_has_help_with_examples(cmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "--help"])
    assert exc.value.code == 0
    assert "examples:" in capsys.readouterr().out


def test_top_level_help_lists_common_commands_first(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert out.index("embed") < out.index("compare") < out.index("verify") < out.index("reference")
    assert cli.main(["nope"]) == 2
