"""Reliability-aware feature and token aggregation utilities."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .quality import QualityCueEstimator, reliability_from_quality


def residual_gate(reliability: torch.Tensor, gate_min: float = 0.8) -> torch.Tensor:
    """Build a residual reliability gate.

    ``gate_min`` prevents hard masking. When reliability is zero, the original
    evidence still keeps ``gate_min`` of its value.
    """

    gate_min = float(gate_min)
    if not 0.0 <= gate_min <= 1.0:
        raise ValueError("gate_min must be in [0, 1]")
    return gate_min + (1.0 - gate_min) * reliability.clamp(0.0, 1.0)


def apply_feature_gate(
    evidence: torch.Tensor,
    reliability: torch.Tensor,
    gate_min: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply residual reliability gating to a feature tensor."""

    if reliability.shape[-2:] != evidence.shape[-2:]:
        reliability = F.interpolate(
            reliability,
            size=evidence.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    gate = residual_gate(reliability, gate_min=gate_min)
    return evidence * gate, gate


def token_reweight(
    weights: torch.Tensor,
    reliability: torch.Tensor,
    gate_min: float = 0.8,
    dim: int = -1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reweight token or attention weights using residual reliability.

    Parameters
    ----------
    weights:
        Original non-negative token weights or attention weights.
    reliability:
        Reliability values broadcastable to ``weights``.
    dim:
        Dimension along which the reweighted values are normalized.
    """

    r_bar = residual_gate(reliability, gate_min=gate_min)
    weighted = weights * r_bar
    return weighted / (weighted.sum(dim=dim, keepdim=True) + eps)


class GeoLaStGate(nn.Module):
    """Self-contained residual reliability gate for bi-temporal features."""

    def __init__(self, gate_min: float = 0.8, quality_smooth_kernel: int = 5) -> None:
        super().__init__()
        self.quality = QualityCueEstimator(smooth_kernel=quality_smooth_kernel)
        self.gate_min = float(gate_min)

    def forward(
        self,
        evidence: torch.Tensor,
        image_t1: torch.Tensor,
        image_t2: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q = self.quality(image_t1, image_t2)
        r = reliability_from_quality(q)
        gated, gate = apply_feature_gate(evidence, r, gate_min=self.gate_min)
        return gated, {"quality": q, "reliability": r, "gate": gate}
