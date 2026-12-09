"""The exported SSCD graph: ResNet-50 trunk, scale-safe GeM, linear projection to 512, scale-safe L2 normalization.

Needs the ``export`` extra (torch, torchvision).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision
from torch import nn

GEM_P = 3.0
TRUNK_CHANNELS = 2048


class SSCDGraph(nn.Module):
    """``sscd_disc_mixup`` rewritten so it neither overflows FP16 nor uses ops the CoreML EP declines.

    GeM is degree-1 homogeneous, so dividing each channel by its spatial max and multiplying back keeps the result
    (the eps floor scales with the max) while every cube stays at or below 1. The L2 norm divides by max |e| first for
    the same reason. Batch-agnostic: the only reshape uses -1.
    """

    def __init__(self, backbone: torchvision.models.ResNet) -> None:
        super().__init__()
        b = backbone
        self.trunk = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool, b.layer1, b.layer2, b.layer3, b.layer4)
        self.fc = b.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [N, 3, 320, 320] normalized images to [N, 512] unit vectors."""
        f = self.trunk(x)
        m = f.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        g = m.reshape(-1, TRUNK_CHANNELS) * (f / m).clamp(min=1e-6).pow(GEM_P).mean(dim=(2, 3)).pow(1.0 / GEM_P)
        e = self.fc(g)
        # e * -1.0 exports as Mul; unary minus exports as Neg, which the CoreML EP declines.
        s = torch.maximum(e.amax(dim=1, keepdim=True), (e * -1.0).amax(dim=1, keepdim=True)).clamp(min=1e-12)
        e = e / s
        # After the division max |e| is exactly 1, so the sum is at least 1 for any nonzero e. The 0.5 floor only
        # applies to an all-zero e, which then comes out as a zero vector that the runtime's unit-norm guard rejects.
        # A floor below FP16's normal range would flush to zero and give 0 * inf = NaN.
        out: torch.Tensor = e * torch.rsqrt((e * e).sum(dim=1, keepdim=True).clamp(min=0.5))
        return out


class UpstreamSSCD(nn.Module):
    """``sscd_disc_mixup`` with Meta's original arithmetic.

    GeM is ``clamp(1e-6).pow(3).mean().pow(1/3)``, then ``F.normalize``. Used in float64 to compute the parity
    reference; it overflows FP16, so it is never exported.
    """

    def __init__(self, backbone: torchvision.models.ResNet) -> None:
        super().__init__()
        b = backbone
        self.trunk = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool, b.layer1, b.layer2, b.layer3, b.layer4)
        self.fc = b.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [N, 3, 320, 320] normalized images to [N, 512] unit vectors."""
        g = self.trunk(x).clamp(min=1e-6).pow(GEM_P).mean(dim=(2, 3)).pow(1.0 / GEM_P)
        return nn.functional.normalize(self.fc(g))


def _backbone(weights: Path) -> torchvision.models.ResNet:
    backbone = torchvision.models.resnet50(num_classes=512)
    # weights_only=True loads tensors through PyTorch's restricted unpickler, never arbitrary objects.
    state = torch.load(weights, map_location="cpu", weights_only=True)  # nosemgrep
    backbone.load_state_dict({k.removeprefix("backbone."): v for k, v in state.items()}, strict=True)
    return backbone


def build(weights: Path) -> SSCDGraph:
    """Load the upstream torchvision-format state dict into ``SSCDGraph`` in eval mode."""
    return SSCDGraph(_backbone(weights)).eval()


def build_upstream(weights: Path) -> UpstreamSSCD:
    """Load the upstream torchvision-format state dict into ``UpstreamSSCD`` in eval mode."""
    return UpstreamSSCD(_backbone(weights)).eval()
