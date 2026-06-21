"""GeoLaSt-D adapter for DisasterAdaptiveNet-style BDA backbones."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


def _logit(x: float) -> float:
    x = min(max(x, 1e-6), 1 - 1e-6)
    return math.log(x / (1 - x))


class QualityCueEstimator(nn.Module):
    """Gradient-mismatch quality cue for pre/post-disaster image pairs."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        ky = kx.t().contiguous()
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3))

    def gradient_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + self.eps)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(self.gradient_magnitude(pre) - self.gradient_magnitude(post))
        mean = diff.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
        std = diff.flatten(1).std(dim=1).view(-1, 1, 1, 1).clamp_min(self.eps)
        return torch.sigmoid((diff - mean) / std)


class GeoLaStDisasterAdaptiveNet(nn.Module):
    """Insert residual reliability gating before BDA prediction."""

    def __init__(
        self,
        cfg,
        gate_min: float = 0.8,
        max_alpha: float = 0.2,
        init_alpha: float = 0.005,
    ) -> None:
        super().__init__()
        try:
            from utils.models import DisasterAdaptiveNet
        except ImportError as exc:
            raise ImportError(
                "DisasterAdaptiveNet is not available. Add the upstream BDA backbone "
                "repository to PYTHONPATH before constructing GeoLaStDisasterAdaptiveNet."
            ) from exc

        self.backbone = DisasterAdaptiveNet(cfg)
        self.quality = QualityCueEstimator()
        self.gate_min = float(gate_min)
        self.max_alpha = float(max_alpha)
        self.logit_alpha = nn.Parameter(torch.tensor(_logit(init_alpha / max_alpha), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return self.max_alpha * torch.sigmoid(self.logit_alpha)

    def reliability_gate(self, x: torch.Tensor, target_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        pre = x[:, :3]
        post = x[:, 3:]
        q = self.quality(pre, post)
        if q.shape[-2:] != target_size:
            q = F.interpolate(q, size=target_size, mode="bilinear", align_corners=False)
        reliability = 1.0 - q
        gate = 1.0 - self.alpha * (1.0 - reliability)
        return gate.clamp(min=self.gate_min, max=1.0), q

    def forward(self, x: torch.Tensor, lookup_tensor: torch.Tensor | None = None) -> torch.Tensor:
        feat_pre = self.backbone.forward_once(x[:, :3])
        feat_post = self.backbone.forward_once(x[:, 3:])
        if lookup_tensor is not None:
            feat_post = self.backbone.conditioning_layer(feat_post, lookup_tensor)
        evidence = torch.cat([feat_pre, feat_post], dim=1)
        gate, _ = self.reliability_gate(x, evidence.shape[-2:])
        return self.backbone.res(evidence * gate)


def load_baseline_weights(net: nn.Module, checkpoint_path: str | Path, strict: bool = False) -> None:
    """Load DataParallel baseline weights into a GeoLaSt-D wrapper."""

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("network", ckpt)
    mapped = {}
    for key, value in state.items():
        clean_key = key[len("module.") :] if key.startswith("module.") else key
        mapped["module.backbone." + clean_key] = value
    net.load_state_dict(mapped, strict=strict)
