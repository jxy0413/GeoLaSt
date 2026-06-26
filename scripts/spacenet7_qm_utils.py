#!/usr/bin/env python
"""Shared utilities for SpaceNet7 natural quality-mismatch diagnostics."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:  # OpenCV is faster, but the scripts keep a PIL/numpy fallback for portability.
    import cv2  # type: ignore
except Exception:  # pragma: no cover - environment-specific path
    cv2 = None  # type: ignore


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
VECTOR_SUFFIXES = {".geojson", ".json"}
PRED_SUFFIXES = {".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
DEFAULT_THRESHOLDS = [round(x / 10.0, 1) for x in range(1, 10)]


def sanitize_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def write_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8) > 127


def write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def read_probability(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        key = "prob" if "prob" in data.files else data.files[0]
        arr = data[key]
    else:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float32)
            if arr.max(initial=0.0) > 1.0:
                arr = arr / 255.0
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim == 3:
        arr = arr[..., -1]
    if arr.max(initial=0.0) > 1.0 or arr.min(initial=0.0) < 0.0:
        arr = 1.0 / (1.0 + np.exp(-arr))
    return np.clip(arr, 0.0, 1.0)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    if radius <= 0:
        return mask
    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask.astype(np.uint8), kernel) > 0
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(img.filter(ImageFilter.MaxFilter(2 * radius + 1))) > 0


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    if min_size <= 1 or not mask.any():
        return mask
    if cv2 is not None:
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = np.zeros_like(mask, dtype=bool)
        for label_idx in range(1, n_labels):
            if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_size:
                keep |= labels == label_idx
        return keep

    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    keep = np.zeros_like(mask, dtype=bool)
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    ys, xs = np.where(mask & ~seen)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if seen[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        component: list[tuple[int, int]] = []
        seen[start_y, start_x] = True
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(component) >= min_size:
            yy, xx = zip(*component)
            keep[np.asarray(yy), np.asarray(xx)] = True
    return keep


def binary_counts(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> tuple[int, int, int, int]:
    pred_b = np.asarray(pred).astype(bool)
    target_b = np.asarray(target).astype(bool)
    if valid is None:
        valid_b = np.ones_like(target_b, dtype=bool)
    else:
        valid_b = np.asarray(valid).astype(bool)
    pred_b = pred_b & valid_b
    target_b = target_b & valid_b
    tp = int(np.logical_and(pred_b, target_b).sum())
    fp = int(np.logical_and(pred_b, ~target_b & valid_b).sum())
    tn = int(np.logical_and(~pred_b, ~target_b & valid_b).sum())
    fn = int(np.logical_and(~pred_b, target_b).sum())
    return tp, fp, tn, fn


def metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    oa = (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "oa": oa}


def binary_metrics(pred: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    return metrics_from_counts(*binary_counts(pred, target, valid))


def fp_outside_gt(
    pred: np.ndarray,
    target: np.ndarray,
    ignore_radius: int,
    valid: np.ndarray | None = None,
) -> tuple[float, int, int]:
    outside = ~dilate_mask(target, ignore_radius)
    if valid is not None:
        outside &= np.asarray(valid).astype(bool)
    denom = int(outside.sum())
    fp = int(np.logical_and(np.asarray(pred).astype(bool), outside).sum())
    return (fp / denom if denom else 0.0), fp, denom


def ncr(prob: np.ndarray, threshold: float, valid: np.ndarray | None = None) -> tuple[float, int, int]:
    pred = np.asarray(prob) >= threshold
    valid_b = np.ones_like(pred, dtype=bool) if valid is None else np.asarray(valid).astype(bool)
    denom = int(valid_b.sum())
    count = int(np.logical_and(pred, valid_b).sum())
    return (count / denom if denom else 0.0), count, denom


def scr(prob: np.ndarray, valid: np.ndarray | None = None) -> float:
    prob = np.asarray(prob, dtype=np.float32)
    if valid is not None:
        valid_b = np.asarray(valid).astype(bool)
        if not valid_b.any():
            return 0.0
        return float(prob[valid_b].mean())
    return float(prob.mean())


def threshold_auc(prob: np.ndarray, thresholds: Sequence[float], valid: np.ndarray | None = None) -> float:
    return float(np.mean([ncr(prob, threshold, valid)[0] for threshold in thresholds]))


def rankdata_average(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearmanr(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[keep]
    y_arr = y_arr[keep]
    if len(x_arr) < 3:
        return float("nan")
    rx = rankdata_average(x_arr)
    ry = rankdata_average(y_arr)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _rgb_to_gray_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if cv2 is not None:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return np.asarray(Image.fromarray(arr).convert("L"), dtype=np.float32) / 255.0


def _box_filter(image: np.ndarray, window: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.boxFilter(image, -1, (window, window), normalize=True, borderType=cv2.BORDER_REFLECT101)
    pad = window // 2
    padded = np.pad(image, ((pad, pad), (pad, pad)), mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    h, w = image.shape
    total = (
        integral[window: window + h, window: window + w]
        - integral[:h, window: window + w]
        - integral[window: window + h, :w]
        + integral[:h, :w]
    )
    return total / float(window * window)


def quality_cue_maps(image: np.ndarray, window: int = 15) -> dict[str, np.ndarray]:
    gray = _rgb_to_gray_float(image)
    if cv2 is not None:
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5, sigmaY=1.5, borderType=cv2.BORDER_REFLECT101)
    else:
        gy, gx = np.gradient(gray)
        lap = np.abs(np.gradient(gx, axis=1) + np.gradient(gy, axis=0))
        blur = np.asarray(
            Image.fromarray(np.clip(gray * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.5)),
            dtype=np.float32,
        ) / 255.0
    sobel = np.sqrt(gx * gx + gy * gy)
    mean = _box_filter(gray, window)
    mean_sq = _box_filter(gray * gray, window)
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    high_freq = np.abs(gray - blur)
    return {
        "laplacian": lap,
        "sobel": sobel,
        "local_contrast": local_std,
        "high_freq": high_freq,
        "brightness": mean,
        "local_std": local_std,
    }


def compute_qms(
    image_a: np.ndarray,
    image_b: np.ndarray,
    valid_mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[float, dict[str, float]]:
    cues_a = quality_cue_maps(image_a)
    cues_b = quality_cue_maps(image_b)
    if valid_mask is None:
        valid = np.ones(image_a.shape[:2], dtype=bool)
    else:
        valid = np.asarray(valid_mask).astype(bool)
    scores: dict[str, float] = {}
    for key in cues_a:
        ratio = np.abs(np.log((cues_a[key] + eps) / (cues_b[key] + eps)))
        values = ratio[valid]
        scores[f"qms_{key}"] = float(values.mean()) if values.size else 0.0
    qms_raw = float(np.mean(list(scores.values()))) if scores else 0.0
    return qms_raw, scores


def parse_month_key(path: Path) -> tuple[int, str] | None:
    text = str(path).replace("\\", "/")
    patterns = [
        r"global_monthly_(\d{4})[_-](\d{2})",
        r"(\d{4})[_-](\d{2})",
        r"(?:month|m)[_-]?(\d{1,2})(?!\d)",
    ]
    match = re.search(patterns[0], text, flags=re.IGNORECASE) or re.search(patterns[1], text, flags=re.IGNORECASE)
    if match and len(match.groups()) == 2:
        year = int(match.group(1))
        month = int(match.group(2))
        return year * 12 + month, f"{year:04d}_{month:02d}"
    match = re.search(patterns[2], text, flags=re.IGNORECASE)
    if match:
        month = int(match.group(1))
        return month, f"m{month:02d}"
    return None


def infer_aoi(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = list(rel.parts)
    lowered = [p.lower() for p in parts]
    marker_names = {
        "images",
        "image",
        "images_masked",
        "mosaics",
        "labels",
        "label",
        "labels_match",
        "labels_match_pix",
        "masks",
        "annotations",
    }
    for idx, part in enumerate(lowered):
        if part in marker_names and idx > 0:
            return sanitize_id(parts[idx - 1])
    if len(parts) >= 3 and lowered[0] in {"train", "test", "val", "sn7_buildings_train"}:
        return sanitize_id(parts[1])
    if len(parts) >= 2:
        return sanitize_id(parts[0])
    return "aoi"


def looks_like_label(path: Path) -> bool:
    low = str(path).lower()
    if path.suffix.lower() in VECTOR_SUFFIXES:
        return any(token in low for token in ("label", "building", "footprint", "geojson"))
    return any(token in low for token in ("label", "mask", "building", "footprint")) and "image" not in low


def looks_like_image(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    return not looks_like_label(path)


def rasterize_vector_label(vector_path: Path, reference_image: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    try:
        import rasterio
        from rasterio.features import rasterize
        from rasterio.transform import Affine
        from shapely.geometry import shape
    except Exception as exc:  # pragma: no cover - dependency-specific path
        raise RuntimeError(
            "Rasterizing SpaceNet7 GeoJSON labels requires rasterio and shapely. "
            "Install them, or provide pre-rasterized mask labels."
        ) from exc

    with vector_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    features = data.get("features", []) if isinstance(data, dict) else []
    geoms = []
    for feat in features:
        geom = feat.get("geometry") if isinstance(feat, dict) else None
        if geom:
            try:
                geoms.append(shape(geom))
            except Exception:
                continue
    if not geoms:
        return np.zeros(shape_hw, dtype=bool)

    with rasterio.open(reference_image) as src:
        transform = src.transform
    burned = rasterize(((geom, 1) for geom in geoms), out_shape=shape_hw, transform=transform, fill=0, dtype="uint8")
    if burned.sum() == 0 and "pix" in str(vector_path).lower():
        burned = rasterize(
            ((geom, 1) for geom in geoms),
            out_shape=shape_hw,
            transform=Affine.identity(),
            fill=0,
            dtype="uint8",
        )
    return burned > 0


def _draw_geojson_geometry(draw: ImageDraw.ImageDraw, geometry: dict, fill: int) -> None:
    geom_type = geometry.get("type", "")
    coords = geometry.get("coordinates", [])
    if geom_type == "Polygon":
        for idx, ring in enumerate(coords):
            if len(ring) >= 3:
                draw.polygon([(float(x), float(y)) for x, y, *_ in ring], fill=fill if idx == 0 else 0)
    elif geom_type == "MultiPolygon":
        for polygon in coords:
            for idx, ring in enumerate(polygon):
                if len(ring) >= 3:
                    draw.polygon([(float(x), float(y)) for x, y, *_ in ring], fill=fill if idx == 0 else 0)


def rasterize_pixel_geojson(vector_path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    """Rasterize SpaceNet7 labels_match_pix GeoJSON using pixel coordinates."""

    height, width = shape_hw
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    with vector_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    for feature in data.get("features", []):
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
        if geometry:
            _draw_geojson_geometry(draw, geometry, 255)
    return np.asarray(canvas, dtype=np.uint8) > 0


def read_or_rasterize_label(label_path: Path, reference_image: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    if label_path.suffix.lower() in VECTOR_SUFFIXES:
        if "pix" in str(label_path).lower():
            return rasterize_pixel_geojson(label_path, shape_hw)
        return rasterize_vector_label(label_path, reference_image, shape_hw)
    mask = read_mask(label_path)
    if mask.shape != shape_hw:
        if cv2 is not None:
            mask = cv2.resize(mask.astype(np.uint8), (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize((shape_hw[1], shape_hw[0]), Image.Resampling.NEAREST)
            ) > 0
    return mask


def load_pixel_polygons_from_csv(csv_path: Path, wanted_filenames: set[str]) -> dict[str, list[str]]:
    """Load pixel-space WKT polygons for selected SpaceNet7 monthly filenames.

    The official SpaceNet7 CSV is large, so this function streams it and keeps
    only geometries whose filename is requested.
    """

    polygons: dict[str, list[str]] = {name: [] for name in wanted_filenames}
    if not csv_path.exists() or not wanted_filenames:
        return polygons
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row.get("filename", "")
            if filename in polygons:
                geom = row.get("geometry", "")
                if geom:
                    polygons[filename].append(geom)
    return polygons


def _draw_shapely_geom(draw: ImageDraw.ImageDraw, geom, fill: int) -> None:
    geom_type = getattr(geom, "geom_type", "")
    if geom_type == "Polygon":
        draw.polygon(list(geom.exterior.coords), fill=fill)
        for interior in geom.interiors:
            draw.polygon(list(interior.coords), fill=0)
    elif geom_type == "MultiPolygon":
        for part in geom.geoms:
            _draw_shapely_geom(draw, part, fill)


def _split_wkt_rings(text: str) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []
    for ring_text in re.findall(r"\(([^()]+)\)", text):
        coords: list[tuple[float, float]] = []
        for pair in ring_text.split(","):
            nums = pair.strip().split()
            if len(nums) >= 2:
                coords.append((float(nums[0]), float(nums[1])))
        if len(coords) >= 3:
            rings.append(coords)
    return rings


def rasterize_pixel_wkts(wkts: Sequence[str], shape_hw: tuple[int, int]) -> np.ndarray:
    """Rasterize SpaceNet7 pixel-space WKT building polygons to a binary mask."""

    height, width = shape_hw
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)

    try:
        from shapely import wkt as shapely_wkt
    except Exception:  # pragma: no cover - fallback path
        shapely_wkt = None

    for geom_text in wkts:
        if not geom_text or geom_text.upper().startswith("POLYGON EMPTY"):
            continue
        if shapely_wkt is not None:
            try:
                geom = shapely_wkt.loads(geom_text)
                _draw_shapely_geom(draw, geom, 255)
                continue
            except Exception:
                pass
        rings = _split_wkt_rings(geom_text)
        for idx, ring in enumerate(rings):
            draw.polygon(ring, fill=255 if idx == 0 else 0)

    return np.asarray(canvas, dtype=np.uint8) > 0


def find_prediction_path(pred_root: Path, model: str, split: str, patch_id: str, filename: str) -> Path | None:
    model_root = pred_root / model
    candidates = []
    for suffix in PRED_SUFFIXES:
        candidates.extend(
            [
                model_root / split / f"{patch_id}{suffix}",
                model_root / split / Path(filename).with_suffix(suffix).name,
                model_root / f"{patch_id}{suffix}",
                model_root / Path(filename).with_suffix(suffix).name,
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def parse_thresholds(text: str | None) -> list[float]:
    if not text:
        return DEFAULT_THRESHOLDS.copy()
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def percentile_ci(values: Sequence[float], alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(arr, 100.0 * alpha / 2.0)), float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))


def format_float(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{value:.6f}"
