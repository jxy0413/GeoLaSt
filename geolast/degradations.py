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


def haze(image: Array, transmission: float = 0.70, atmospheric_light: float = 255.0) -> Array:
    out = image.astype(np.float32) * transmission + atmospheric_light * (1.0 - transmission)
    return _uint8(out)


def local_blur(image: Array, radius: float = 3.0, sigma: float = 38.0, threshold: float = 0.62, seed: int = 0) -> Array:
    """Apply spatially local blur with a deterministic smooth mask."""

    blurred = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    noise = rng.random(image.shape[:2]).astype(np.float32)
    mask = cv2.GaussianBlur(noise, (0, 0), sigmaX=sigma, sigmaY=sigma)
    min_v, max_v = float(mask.min()), float(mask.max())
    if max_v > min_v:
        mask = (mask - min_v) / (max_v - min_v)
    mask = (mask > threshold).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, sigma / 8.0), sigmaY=max(1.0, sigma / 8.0))
    mask = np.clip(mask[..., None], 0.0, 1.0)
    out = image.astype(np.float32) * (1.0 - mask) + blurred.astype(np.float32) * mask
    return _uint8(out)


def get_degradation(name: str, strength: str = "medium") -> Degradation:
    """Return a predefined degradation by name and strength."""

    key = (name.lower(), strength.lower())
    table: dict[tuple[str, str], Degradation] = {
        ("blur", "weak"): Degradation("blur", "weak", lambda x: gaussian_blur(x, radius=1.5)),
        ("blur", "medium"): Degradation("blur", "medium", lambda x: gaussian_blur(x, radius=3.0)),
        ("blur", "strong"): Degradation("blur", "strong", lambda x: gaussian_blur(x, radius=5.0)),
        ("defocus_blur", "weak"): Degradation("defocus_blur", "weak", lambda x: defocus_blur(x, radius=2)),
        ("defocus_blur", "medium"): Degradation("defocus_blur", "medium", lambda x: defocus_blur(x, radius=4)),
        ("defocus_blur", "strong"): Degradation("defocus_blur", "strong", lambda x: defocus_blur(x, radius=6)),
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
        ("haze", "weak"): Degradation("haze", "weak", lambda x: haze(x, transmission=0.85)),
        ("haze", "medium"): Degradation("haze", "medium", lambda x: haze(x, transmission=0.70)),
        ("haze", "strong"): Degradation("haze", "strong", lambda x: haze(x, transmission=0.55)),
        ("local_blur", "medium"): Degradation(
            "local_blur",
            "medium",
            lambda x: local_blur(x, radius=3.0, sigma=38.0, threshold=0.62),
        ),
        ("jpeg", "q35"): Degradation("jpeg", "q35", lambda x: jpeg_compression(x, quality=35)),
    }
    if key not in table:
        available = ", ".join(f"{k[0]}:{k[1]}" for k in sorted(table))
        raise KeyError(f"Unknown degradation {name}:{strength}. Available: {available}")
    return table[key]
