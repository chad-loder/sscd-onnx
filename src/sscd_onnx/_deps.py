"""Optional-dependency imports with an install hint in the error."""

from __future__ import annotations

import importlib
from types import ModuleType

INSTALL_HINT = {
    "onnxruntime": "pip install 'sscd-onnx[cpu]'   (or 'sscd-onnx[gpu]' for CUDA and TensorRT)",
    "torch": "pip install 'sscd-onnx[export]'",
    "torchvision": "pip install 'sscd-onnx[export]'",
    "onnx": "pip install 'sscd-onnx[export]'",
}


class MissingDependencyError(ImportError):
    """An optional dependency is not installed; the message gives the install command."""


def require(module: str, purpose: str) -> ModuleType:
    """Import ``module`` or raise ``MissingDependencyError`` naming the extra that provides it."""
    try:
        # Every caller passes a literal module name.
        return importlib.import_module(module)  # nosemgrep
    except ImportError as exc:
        top = module.split(".", 1)[0]
        hint = INSTALL_HINT.get(top, f"pip install {top}")
        raise MissingDependencyError(
            f"{purpose} needs {top}, which is not installed. Install it with:\n  {hint}"
        ) from exc
