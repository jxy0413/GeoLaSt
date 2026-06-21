"""Controlled diagnostic pair construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .degradations import Degradation


@dataclass(frozen=True)
class DiagnosticPair:
    """A constructed diagnostic pair."""

    kind: str
    image_a: np.ndarray
    image_b: np.ndarray
    label: np.ndarray
    orientation: str = "normal"
    degradation: str = "none"


def normal_pair(x1: np.ndarray, x2: np.ndarray, label: np.ndarray) -> DiagnosticPair:
    return DiagnosticPair("normal", x1, x2, label, orientation="normal")


def same_image_controls(x1: np.ndarray, x2: np.ndarray) -> list[DiagnosticPair]:
    zero1 = np.zeros(x1.shape[:2], dtype=np.uint8)
    zero2 = np.zeros(x2.shape[:2], dtype=np.uint8)
    return [
        DiagnosticPair("same", x1, x1, zero1, orientation="T1"),
        DiagnosticPair("same", x2, x2, zero2, orientation="T2"),
    ]


def no_change_degraded(image: np.ndarray, degradation: Degradation) -> list[DiagnosticPair]:
    degraded = degradation(image)
    zero = np.zeros(image.shape[:2], dtype=np.uint8)
    label = f"{degradation.name}:{degradation.strength}"
    return [
        DiagnosticPair("no_change_degraded", image, degraded, zero, orientation="forward", degradation=label),
        DiagnosticPair("no_change_degraded", degraded, image, zero, orientation="reverse", degradation=label),
    ]


def real_change_degraded(
    x1: np.ndarray,
    x2: np.ndarray,
    label: np.ndarray,
    degradation: Degradation,
) -> list[DiagnosticPair]:
    tag = f"{degradation.name}:{degradation.strength}"
    return [
        DiagnosticPair("real_change_degraded", x1, degradation(x2), label, orientation="T2_degraded", degradation=tag),
        DiagnosticPair("real_change_degraded", degradation(x1), x2, label, orientation="T1_degraded", degradation=tag),
    ]


def build_no_change_suite(images: Iterable[np.ndarray], degradations: Iterable[Degradation]) -> list[DiagnosticPair]:
    pairs: list[DiagnosticPair] = []
    for image in images:
        for degradation in degradations:
            pairs.extend(no_change_degraded(image, degradation))
    return pairs
