"""SSCD copy-detection descriptors (Meta's ``sscd_disc_mixup``) on ONNX Runtime.

```python
from sscd_onnx import SSCD

model = SSCD()
emb = model.embed(["a.jpg", "b.jpg"])
model.is_copy(emb[0], emb[1])
```

``SSCD`` is the high-level API; ``Embedder`` runs preprocessed tensors on one runtime.
"""

from sscd_onnx._version import __version__
from sscd_onnx.api import DEFAULT_THRESHOLD, SSCD
from sscd_onnx.preprocess import EMBED_SIZE, INPUT_SIZE, ImageDecodeError, load_image, preprocess, reference_loader
from sscd_onnx.runtime import Embedder, GuardError, RuntimeMismatchError

__all__ = [
    "DEFAULT_THRESHOLD",
    "EMBED_SIZE",
    "INPUT_SIZE",
    "SSCD",
    "Embedder",
    "GuardError",
    "ImageDecodeError",
    "RuntimeMismatchError",
    "__version__",
    "load_image",
    "preprocess",
    "reference_loader",
]
