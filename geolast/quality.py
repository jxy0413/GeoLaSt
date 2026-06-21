"""Quality-inconsistency cues used by GeoLaSt.

The quality map estimated here is not a change probability map. A high value
means that local bi-temporal evidence may be unreliable because low-level image
quality differs between the two observations.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class QualityCueEstimator(nn.Module):
    """Estimate a soft quality-inconsistency map from two image tensors.

    Parameters
    ----------
    smooth_kernel:
        Kernel size for local smoothing of the normalized cue differences.
    eps:
        Numerical stability constant.

    Notes
    -----
    Inputs are expected to be tensors of shape ``[B, C, H, W]``. For best
    interpretability, use images scaled to ``[0, 1]`` before dataset
    normalization. If a backbone receives normalized tensors, unnormalize them
    before calling this module.
    """

    def __init__(self, smooth_kernel: int = 5, eps: float = 1e-6) -> None:
        super().__init__()
        if smooth_kernel % 2 == 0:
            raise ValueError("smooth_kernel must be odd")
        self.smooth_kernel = int(smooth_kernel)
        self.eps = float(eps)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 8.0
        sobel_y = sobel_x.t().contiguous()
        laplace = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplace", laplace.view(1, 1, 3, 3))

    def _gray(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
        return x.mean(dim=1, keepdim=True)

    def gradient_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        gray = self._gray(x)
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.sqrt(gx.square() + gy.square() + self.eps)

    def laplacian_energy(self, x: torch.Tensor) -> torch.Tensor:
        gray = self._gray(x)
        return F.conv2d(gray, self.laplace, padding=1).abs()

    def local_variance(self, x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        gray = self._gray(x)
        mean = F.avg_pool2d(gray, kernel_size, stride=1, padding=kernel_size // 2)
        mean_sq = F.avg_pool2d(gray.square(), kernel_size, stride=1, padding=kernel_size // 2)
        return (mean_sq - mean.square()).clamp_min(0.0)

    def _relative_difference(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a - b).abs() / (a.abs() + b.abs() + self.eps)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        grad_q = self._relative_difference(self.gradient_magnitude(x1), self.gradient_magnitude(x2))
        lap_q = self._relative_difference(self.laplacian_energy(x1), self.laplacian_energy(x2))
        var_q = self._relative_difference(self.local_variance(x1), self.local_variance(x2))

        q = (grad_q + lap_q + var_q) / 3.0
        q = q.clamp(0.0, 1.0)
        q = F.avg_pool2d(
            q,
            kernel_size=self.smooth_kernel,
            stride=1,
            padding=self.smooth_kernel // 2,
        )
        return q.clamp(0.0, 1.0)


def reliability_from_quality(q: torch.Tensor) -> torch.Tensor:
    """Convert quality inconsistency ``Q`` to reliability ``R``."""

    return (1.0 - q).clamp(0.0, 1.0)
