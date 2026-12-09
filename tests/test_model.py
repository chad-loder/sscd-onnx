from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from torch import Tensor

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")

from torch.nn import functional as F  # noqa: E402

from sscd_onnx.model import SSCDGraph  # noqa: E402


@pytest.fixture(scope="module")
def graph() -> SSCDGraph:
    torch.manual_seed(0)
    return SSCDGraph(torchvision.models.resnet50(num_classes=512)).eval()


def upstream(g: SSCDGraph, x: Tensor) -> Tensor:
    """SSCD's GlobalGeMPool2d + fc + F.normalize."""
    f = g.trunk(x)
    pooled = f.clamp(min=1e-6).pow(3.0).mean(dim=(2, 3)).pow(1.0 / 3.0)
    return F.normalize(g.fc(pooled))


def test_matches_upstream_head(graph: SSCDGraph) -> None:
    x = torch.randn(3, 3, 320, 320)
    with torch.inference_mode():
        torch.testing.assert_close(graph(x), upstream(graph, x), rtol=0, atol=1e-5)


@pytest.mark.parametrize("n", [1, 3, 11])
def test_batch_agnostic(graph: SSCDGraph, n: int) -> None:
    x = torch.randn(n, 3, 320, 320)
    with torch.inference_mode():
        full = graph(x)
        rows = torch.cat([graph(x[i : i + 1]) for i in range(n)])
    torch.testing.assert_close(full, rows, rtol=0, atol=1e-5)


def test_all_zero_embedding_is_zero_not_nan(graph: SSCDGraph) -> None:
    g = SSCDGraph(torchvision.models.resnet50(num_classes=512)).eval()
    with torch.no_grad():
        g.fc.weight.zero_()
        g.fc.bias.zero_()
        out = g(torch.randn(2, 3, 320, 320))
    assert torch.isfinite(out).all()
    assert (out == 0).all()


def test_fp16_head_does_not_overflow(graph: SSCDGraph) -> None:
    f = torch.full((2, 2048, 10, 10), 200.0, dtype=torch.float16)
    m = f.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    g = m.reshape(-1, 2048) * (f / m).clamp(min=1e-6).pow(3.0).mean(dim=(2, 3)).pow(1.0 / 3.0)
    assert torch.isfinite(g).all()
    assert torch.isinf(f.pow(3.0).mean(dim=(2, 3))).any()
