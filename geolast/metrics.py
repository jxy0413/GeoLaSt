"""Metrics for D-LCA diagnostics."""

from __future__ import annotations

import cv2
import numpy as np


def binary_metrics(pred: np.ndarray, target: np.ndarray, eps: float = 1e-10) -> dict[str, float]:
    pred_b = pred.astype(bool)
    target_b = target.astype(bool)
    tp = float(np.logical_and(pred_b, target_b).sum())
    fp = float(np.logical_and(pred_b, ~target_b).sum())
    fn = float(np.logical_and(~pred_b, target_b).sum())
    precision = tp / max(tp + fp, eps)
    recall = tp / max(tp + fn, eps)
    f1 = 2.0 * precision * recall / max(precision + recall, eps)
    iou = tp / max(tp + fp + fn, eps)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def nuisance_change_response(prob_or_mask: np.ndarray, threshold: float | None = None) -> float:
    """NCR: predicted changed fraction under no-change construction."""

    if threshold is None:
        mask = prob_or_mask.astype(bool)
    else:
        mask = prob_or_mask >= threshold
    return float(mask.mean())


def soft_change_response(prob: np.ndarray) -> float:
    return float(np.asarray(prob, dtype=np.float32).mean())


def ncr_auc(prob: np.ndarray, thresholds: list[float] | tuple[float, ...]) -> float:
    """Threshold-averaged NCR. This is not ROC-AUC."""

    return float(np.mean([nuisance_change_response(prob, threshold=t) for t in thresholds]))


def dilate_mask(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def fp_outside_gt(pred_mask: np.ndarray, target: np.ndarray, ignore_radius: int = 3, eps: float = 1e-10) -> float:
    target_plus = dilate_mask(target, radius=ignore_radius)
    outside = ~target_plus
    fp = np.logical_and(pred_mask.astype(bool), outside).sum()
    return float(fp / max(float(outside.sum()), eps))


def delta_fp_out(
    degraded_pred: np.ndarray,
    normal_pred: np.ndarray,
    target: np.ndarray,
    ignore_radius: int = 3,
) -> float:
    return fp_outside_gt(degraded_pred, target, ignore_radius) - fp_outside_gt(normal_pred, target, ignore_radius)
