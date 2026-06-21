"""GeoLaSt-S adapter for SCanNet-style semantic change detection.

This module assumes that the upstream SCanNet repository is installed or added
to ``PYTHONPATH``. It does not vendor SCanNet code.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class GeoLaStSCanNetMixin:
    """Mixin that adds a residual reliability gate to SCanNet's CD branch."""

    def _init_geolast_gate(self, gate_min: float = 0.8, gate_alpha_init: float = 1.0) -> None:
        self.gate_min = float(gate_min)
        gate_alpha_init = min(max(float(gate_alpha_init), 1e-4), 1.0 - 1e-4)
        self.gate_alpha_logit = nn.Parameter(torch.logit(torch.tensor(gate_alpha_init)))

        self.register_buffer("mean_a", torch.tensor([113.40, 114.08, 116.45]).view(1, 3, 1, 1))
        self.register_buffer("std_a", torch.tensor([48.30, 46.27, 48.14]).view(1, 3, 1, 1))
        self.register_buffer("mean_b", torch.tensor([111.07, 114.04, 118.18]).view(1, 3, 1, 1))
        self.register_buffer("std_b", torch.tensor([49.41, 47.01, 47.94]).view(1, 3, 1, 1))

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _denormalize_scannet(self, x: torch.Tensor, time: str) -> torch.Tensor:
        if time == "A":
            return x * self.std_a + self.mean_a
        if time == "B":
            return x * self.std_b + self.mean_b
        raise ValueError(time)

    def _gradient_magnitude(self, raw: torch.Tensor) -> torch.Tensor:
        gray = raw.mean(dim=1, keepdim=True)
        grad_x = F.conv2d(gray, self.sobel_x, padding=1)
        grad_y = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)

    def reliability_gate(self, x1: torch.Tensor, x2: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        raw1 = self._denormalize_scannet(x1, "A")
        raw2 = self._denormalize_scannet(x2, "B")
        grad1 = self._gradient_magnitude(raw1)
        grad2 = self._gradient_magnitude(raw2)
        q = torch.abs(grad1 - grad2) / (grad1 + grad2 + 1e-6)
        q = F.avg_pool2d(q.clamp(0.0, 1.0), kernel_size=5, stride=1, padding=2)
        reliability = 1.0 - q
        base_gate = self.gate_min + (1.0 - self.gate_min) * reliability
        alpha = torch.sigmoid(self.gate_alpha_logit)
        gate = 1.0 - alpha * (1.0 - base_gate)
        return F.interpolate(gate, size=size, mode="bilinear", align_corners=False)


def build_geolast_scannet(
    in_channels: int = 3,
    num_classes: int = 7,
    input_size: int = 512,
    gate_min: float = 0.8,
    gate_alpha_init: float = 1.0,
):
    """Create a GeoLaSt-SCanNet class instance from an installed SCanNet repo."""

    try:
        from models.SCanNet import SCanNet
    except ImportError as exc:
        raise ImportError(
            "SCanNet is not available. Add the upstream SCanNet repository to PYTHONPATH "
            "before calling build_geolast_scannet()."
        ) from exc

    class GeoLaStSCanNet(GeoLaStSCanNetMixin, SCanNet):
        def __init__(self):
            SCanNet.__init__(
                self,
                in_channels=in_channels,
                num_classes=num_classes,
                input_size=input_size,
            )
            self._init_geolast_gate(gate_min=gate_min, gate_alpha_init=gate_alpha_init)

        def forward(self, x1, x2):
            x_size = x1.size()
            feat1, x1_low = self.base_forward(x1)
            feat2, x2_low = self.base_forward(x2)
            feat1, feat2, xc = self.CD_forward(feat1, feat2)

            feat1 = self.Dec1(feat1, x1_low)
            feat2 = self.Dec2(feat2, x2_low)
            xc_low = torch.cat([x1_low, x2_low], 1)
            xc = self.DecCD(xc, xc_low)

            x = torch.cat([feat1, feat2, xc], 1)
            x = self.transformer(x)
            feat1 = x[:, 0:128, :, :]
            feat2 = x[:, 128:256, :, :]
            xc = x[:, 256:, :, :]

            xc = xc * self.reliability_gate(x1, x2, xc.shape[-2:])
            out1 = self.classifierA(feat1)
            out2 = self.classifierB(feat2)
            change = self.classifierCD(xc)
            return (
                F.interpolate(change, x_size[2:], mode="bilinear", align_corners=False),
                F.interpolate(out1, x_size[2:], mode="bilinear", align_corners=False),
                F.interpolate(out2, x_size[2:], mode="bilinear", align_corners=False),
            )

    return GeoLaStSCanNet()
