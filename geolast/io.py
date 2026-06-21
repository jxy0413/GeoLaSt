"""Small IO helpers used by example diagnostic tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def read_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_binary_mask(path: str | Path, threshold: int = 127) -> np.ndarray:
    return (np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > threshold).astype(np.uint8)


def write_rgb(path: str | Path, image: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(path)
