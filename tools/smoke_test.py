#!/usr/bin/env python
"""Run a lightweight sanity check for the GeoLaSt core package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geolast.degradations import get_degradation
from geolast.metrics import binary_metrics, delta_fp_out, ncr_auc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-torch",
        action="store_true",
        help="Run only degradation and metric checks. Useful before installing PyTorch.",
    )
    return parser.parse_args()


def run_numpy_checks() -> None:
    np.random.seed(7)

    rgb = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    degraded = get_degradation("motion_blur", "len9_angle45")(rgb)
    assert degraded.shape == rgb.shape

    prob = np.random.rand(64, 64).astype(np.float32)
    auc = ncr_auc(prob, thresholds=[0.1, 0.5, 0.9])
    assert 0.0 <= auc <= 1.0

    target = np.zeros((64, 64), dtype=np.uint8)
    target[16:32, 16:32] = 1
    normal = prob > 0.8
    degraded_pred = prob > 0.5
    metrics = binary_metrics(degraded_pred, target)
    delta = delta_fp_out(degraded_pred, normal, target, ignore_radius=3)
    assert set(metrics) == {"precision", "recall", "f1", "iou"}
    assert isinstance(delta, float)


def run_torch_checks() -> None:
    import torch

    from geolast.gates import GeoLaStGate, token_reweight

    torch.manual_seed(7)
    image_t1 = torch.rand(2, 3, 64, 64)
    image_t2 = torch.rand(2, 3, 64, 64)
    evidence = torch.rand(2, 16, 16, 16)
    gate = GeoLaStGate(gate_min=0.8)
    gated, aux = gate(evidence, image_t1, image_t2)

    assert gated.shape == evidence.shape
    assert aux["quality"].shape == (2, 1, 64, 64)
    assert float(aux["gate"].min()) >= 0.8 - 1e-6
    assert float(aux["gate"].max()) <= 1.0 + 1e-6

    weights = torch.ones(2, 4)
    reliability = torch.tensor([[1.0, 0.5, 0.25, 0.0], [0.2, 0.4, 0.6, 0.8]])
    reweighted = token_reweight(weights, reliability, gate_min=0.8, dim=1)
    assert torch.allclose(reweighted.sum(dim=1), torch.ones(2), atol=1e-5)


def main() -> None:
    args = parse_args()
    run_numpy_checks()
    if not args.no_torch:
        run_torch_checks()
    print("GeoLaSt smoke test passed.")


if __name__ == "__main__":
    main()
