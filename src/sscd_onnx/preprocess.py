"""The one preprocessing contract for the SSCD graphs.

Contract: decode with Pillow, apply the EXIF orientation, take the first frame, convert to RGB, squash to 320x320
with Pillow bilinear (which antialiases when downscaling), width first and then height, scale to [0, 1], subtract the
ImageNet mean and divide by the ImageNet std. Output is float32, RGB, CHW.

This matches torchvision's ``Resize([320, 320])`` on a PIL image followed by ``ToTensor`` and ``Normalize``, which is
how the reference SSCD model was evaluated. The match is exact with Pillow before 13; Pillow 13 resizes height first
for some portrait images, which differs by one 8-bit level, and this contract keeps the earlier order. OpenCV ``cv2.resize`` is not a substitute: ``INTER_LINEAR`` does not
antialias and moves embeddings by up to 0.25 cosine on large downscales.
"""

from __future__ import annotations

import io
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

INPUT_SIZE = 320
EMBED_SIZE = 512
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_MAX_PIXELS = 50_000_000

ImageSource = str | Path | bytes | BinaryIO | Image.Image

_SIXTEEN_BIT_MODES = frozenset({"I;16", "I;16B", "I;16L", "I;16N", "I"})


class ImageDecodeError(ValueError):
    """The input could not be decoded into an image the model accepts."""


def _open(source: ImageSource) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, bytes):
        return Image.open(io.BytesIO(source))
    return Image.open(source)


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in _SIXTEEN_BIT_MODES:
        # convert("RGB") clips 16-bit samples at 255. Keeping the high byte matches libpng's 16-to-8 strip, which
        # Pillow applies to 16-bit RGB PNGs and the browser package applies to every 16-bit PNG.
        arr = np.asarray(img, dtype=np.int64)
        img = Image.fromarray(np.clip(arr >> 8, 0, 255).astype(np.uint8))
    return img.convert("RGB")


def load_image(source: ImageSource, *, exif: bool = True, max_pixels: int = DEFAULT_MAX_PIXELS) -> Image.Image:
    """Decode ``source`` into an RGB image under the contract.

    Args:
        source: path, encoded bytes, binary file object or an already decoded ``PIL.Image``.
        exif: apply the EXIF orientation tag. ``False`` reproduces SSCD's ``default_loader`` (see ``reference_loader``).
        max_pixels: reject images with more pixels than this before decoding the pixel data.

    Raises:
        ImageDecodeError: unreadable data, or more pixels than ``max_pixels``.
    """
    try:
        img = _open(source)
        width, height = img.size
        if width * height > max_pixels:
            raise ImageDecodeError(f"{width}x{height} exceeds max_pixels={max_pixels}")  # noqa: TRY301
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)
        if exif:
            img = ImageOps.exif_transpose(img)
        return _to_rgb(img)
    except ImageDecodeError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageDecodeError(str(exc)) from exc


def reference_loader(source: ImageSource, *, max_pixels: int = DEFAULT_MAX_PIXELS) -> Image.Image:
    """Decode without applying EXIF orientation, as SSCD's own loader does; the published CD10K numbers use this."""
    return load_image(source, exif=False, max_pixels=max_pixels)


def preprocess(img: Image.Image) -> NDArray[np.float32]:
    """Turn an RGB image into the model input: float32 [3, 320, 320], normalized."""
    if img.mode != "RGB":
        raise ImageDecodeError(f"expected an RGB image, got mode {img.mode!r}; decode with load_image()")
    # Width first, then height, as two calls: Pillow 13 resizes height first for some portrait images, which rounds
    # differently by one level and moves vectors of low-detail images outside the parity bound.
    resized = img.resize((INPUT_SIZE, img.height), Image.Resampling.BILINEAR)
    resized = resized.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def preprocess_batch(images: Iterable[Image.Image]) -> NDArray[np.float32]:
    """Stack ``preprocess`` outputs into [N, 3, 320, 320]."""
    arrays = [preprocess(img) for img in images]
    if not arrays:
        return np.empty((0, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    return np.stack(arrays)
