from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sscd_onnx.preprocess import (
    MEAN,
    STD,
    ImageDecodeError,
    load_image,
    preprocess,
    preprocess_batch,
    reference_loader,
)


def gradient(w: int = 640, h: int = 480) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.stack([xx * 255 // w, yy * 255 // h, (xx + yy) * 255 // (w + h)], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def jpeg_bytes(img: Image.Image, orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    img.save(buf, "JPEG", quality=95, exif=exif.tobytes())
    return buf.getvalue()


def test_matches_torchvision_reference() -> None:
    T = pytest.importorskip("torchvision.transforms")
    tf = T.Compose([T.Resize([320, 320]), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    img = reference_loader(jpeg_bytes(gradient()))
    np.testing.assert_array_equal(preprocess(img), tf(img).numpy())


def test_resize_is_width_first_on_every_pillow() -> None:
    arr = np.random.default_rng(0).integers(0, 256, (500, 333, 3), dtype=np.uint8)
    x = preprocess(Image.fromarray(arr))
    resized = np.rint((x.transpose(1, 2, 0) * STD + MEAN) * 255).astype(np.uint8)
    assert hashlib.sha256(resized.tobytes()).hexdigest().startswith("2708d7a24284")


def test_output_contract() -> None:
    x = preprocess(gradient())
    assert x.shape == (3, 320, 320)
    assert x.dtype == np.float32
    assert x.flags.c_contiguous
    assert preprocess_batch([gradient(), gradient()]).shape == (2, 3, 320, 320)
    assert preprocess_batch([]).shape == (0, 3, 320, 320)


def test_exif_orientation_applied_only_by_load_image() -> None:
    data = jpeg_bytes(gradient(640, 480), orientation=6)
    assert load_image(data).size == (480, 640)
    assert reference_loader(data).size == (640, 480)


def test_sources_agree(tmp_path: Path) -> None:
    data = jpeg_bytes(gradient())
    p = tmp_path / "a.jpg"
    p.write_bytes(data)
    a = preprocess(load_image(p))
    np.testing.assert_array_equal(a, preprocess(load_image(data)))
    np.testing.assert_array_equal(a, preprocess(load_image(io.BytesIO(data))))
    np.testing.assert_array_equal(a, preprocess(load_image(str(p))))


def test_sixteen_bit_is_scaled_not_clipped() -> None:
    arr = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 16).astype(np.uint16)
    src = Image.fromarray(arr)
    assert src.mode.startswith("I;16")
    img = load_image(src)
    assert img.mode == "RGB"
    got = np.asarray(img)[..., 0]
    np.testing.assert_array_equal(got, arr >> 8)


def test_sixteen_bit_with_small_values_is_dark() -> None:
    arr = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) % 256
    got = np.asarray(load_image(Image.fromarray(arr)))
    assert got.max() == 0


def test_animated_takes_first_frame() -> None:
    frames = [Image.new("RGB", (32, 32), c) for c in ((255, 0, 0), (0, 0, 255))]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:])
    img = load_image(buf.getvalue())
    r, _, b = np.asarray(img)[0, 0]
    assert r > 200
    assert b < 50


def test_max_pixels() -> None:
    with pytest.raises(ImageDecodeError, match="max_pixels"):
        load_image(jpeg_bytes(gradient()), max_pixels=1000)


def test_garbage_raises() -> None:
    with pytest.raises(ImageDecodeError):
        load_image(b"not an image")


def test_non_rgb_rejected_by_preprocess() -> None:
    with pytest.raises(ImageDecodeError, match="RGB"):
        preprocess(Image.new("L", (10, 10)))
