"""Controlled degradations for D-LCA diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageFilter


Array = np.ndarray


@dataclass(frozen=True)
class Degradation:
    """A named image-quality degradation used in diagnostic pair construction."""

    name: str
    strength: str
    fn: Callable[[Array], Array]

    def __call__(self, image: Array) -> Array:
        return self.fn(image)


def _uint8(image: Array) -> Array:
    return np.clip(image, 0, 255).astype(np.uint8)


def gaussian_blur(image: Array, radius: float = 3.0) -> Array:
    return np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)


def defocus_blur(image: Array, radius: int = 4) -> Array:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel = (x * x + y * y <= radius * radius).astype(np.float32)
    kernel /= max(float(kernel.sum()), 1.0)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT101).astype(np.uint8)


def motion_blur(image: Array, length: int = 9, angle: float = 45.0) -> Array:
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (length, length))
    kernel /= max(float(kernel.sum()), 1.0)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT101).astype(np.uint8)


def downsample_upsample(image: Array, scale: float = 0.5) -> Array:
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.uint8)


def jpeg_compression(image: Array, quality: int = 35) -> Array:
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed for JPEG degradation")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.uint8)


def get_degradation(name: str, strength: str = "medium") -> Degradation:
    """Return a predefined degradation by name and strength."""

    key = (name.lower(), strength.lower())
    table: dict[tuple[str, str], Degradation] = {
        ("blur", "medium"): Degradation("blur", "medium", lambda x: gaussian_blur(x, radius=3.0)),
        ("defocus_blur", "medium"): Degradation("defocus_blur", "medium", lambda x: defocus_blur(x, radius=4)),
        ("motion_blur", "len9_angle45"): Degradation(
            "motion_blur",
            "len9_angle45",
            lambda x: motion_blur(x, length=9, angle=45.0),
        ),
        ("downsample_upsample", "s050"): Degradation(
            "downsample_upsample",
            "s050",
            lambda x: downsample_upsample(x, scale=0.5),
        ),
        ("jpeg", "q35"): Degradation("jpeg", "q35", lambda x: jpeg_compression(x, quality=35)),
    }
    if key not in table:
        available = ", ".join(f"{k[0]}:{k[1]}" for k in sorted(table))
        raise KeyError(f"Unknown degradation {name}:{strength}. Available: {available}")
    return table[key]
