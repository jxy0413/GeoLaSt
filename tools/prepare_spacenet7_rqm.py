#!/usr/bin/env python
"""Prepare SpaceNet7-derived natural quality-mismatch BCD pairs.

The script builds a BCD-style dataset from monthly SpaceNet7 image mosaics
and building footprint labels. It does not apply synthetic degradation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spacenet7_qm_utils import (  # noqa: E402
    IMAGE_SUFFIXES,
    VECTOR_SUFFIXES,
    compute_qms,
    dilate_mask,
    infer_aoi,
    load_pixel_polygons_from_csv,
    looks_like_image,
    looks_like_label,
    parse_month_key,
    read_or_rasterize_label,
    read_rgb,
    remove_small_components,
    rasterize_pixel_wkts,
    sanitize_id,
    write_mask,
    write_rgb,
)


DOWNLOAD_HINT = """SpaceNet7 data was not discovered.

Expected a directory containing SN7_buildings_train after extraction. Official data:
  aws s3 cp --no-sign-request s3://spacenet-dataset/spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz .
  aws s3 cp --no-sign-request s3://spacenet-dataset/spacenet/SN7_buildings/tarballs/SN7_buildings_train_csvs.tar.gz .

HTTPS:
  https://spacenet-dataset.s3.amazonaws.com/spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz
  https://spacenet-dataset.s3.amazonaws.com/spacenet/SN7_buildings/tarballs/SN7_buildings_train_csvs.tar.gz
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/SpaceNet7"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/spacenet7_rqm/data"))
    parser.add_argument(
        "--pixel-csv",
        type=Path,
        default=None,
        help="SpaceNet7 pixel-space polygon CSV. Defaults to <data-root>/csvs/sn7_train_ground_truth_pix.csv.",
    )
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260621)
    parser.add_argument("--nochange-gaps", default="1,2,3,6")
    parser.add_argument("--change-gaps", default="6,12,18,23")
    parser.add_argument("--nochange-max-ratio", type=float, default=0.001)
    parser.add_argument("--change-min-ratio", type=float, default=0.002)
    parser.add_argument("--change-max-ratio", type=float, default=0.20)
    parser.add_argument("--min-change-pixels", type=int, default=64)
    parser.add_argument("--min-component-size", type=int, default=16)
    parser.add_argument("--ignore-radius-nochange", type=int, default=3)
    parser.add_argument("--qms-ignore-radius-change", type=int, default=5)
    parser.add_argument("--min-valid-ratio", type=float, default=0.80)
    parser.add_argument("--limit-aois", type=int, default=0, help="Smoke-test limit after split assignment; 0 uses all AOIs.")
    parser.add_argument("--limit-pairs-per-aoi", type=int, default=0, help="Smoke-test limit per AOI and pair type.")
    parser.add_argument("--limit-patches-per-pair", type=int, default=0, help="Smoke-test limit per month pair.")
    parser.add_argument("--force", action="store_true", help="Allow writing into an existing output root.")
    return parser.parse_args()


def parse_int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def discover_monthly_records(data_root: Path) -> dict[str, dict[str, dict[int, Path]]]:
    files = [p for p in data_root.rglob("*") if p.is_file()]
    records: dict[str, dict[str, dict[int, Path]]] = defaultdict(lambda: {"images": {}, "labels": {}})

    for path in files:
        suffix = path.suffix.lower()
        if suffix not in IMAGE_SUFFIXES and suffix not in VECTOR_SUFFIXES:
            continue
        month = parse_month_key(path)
        if month is None:
            continue
        month_key, _ = month
        aoi = infer_aoi(path, data_root)
        if looks_like_label(path):
            existing = records[aoi]["labels"].get(month_key)
            if existing is None or label_path_priority(path) > label_path_priority(existing):
                records[aoi]["labels"][month_key] = path
        elif looks_like_image(path):
            records[aoi]["images"].setdefault(month_key, path)

    clean_records = {}
    for aoi, data in records.items():
        common = sorted(set(data["images"]).intersection(data["labels"]))
        if len(common) >= 2:
            clean_records[aoi] = {
                "images": {m: data["images"][m] for m in common},
                "labels": {m: data["labels"][m] for m in common},
            }
    return clean_records


def label_path_priority(path: Path) -> int:
    low = str(path).lower().replace("\\", "/")
    if "labels_match_pix" in low or "pix" in low:
        return 4
    if "labels_match" in low:
        return 3
    if "label" in low:
        return 2
    return 1


def monthly_filename_key(image_path: Path) -> str:
    """Return the key used by SpaceNet7 pixel CSV for a monthly mosaic."""

    return image_path.stem


def assign_aoi_splits(aois: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    shuffled = sorted(aois)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(round(n * 0.60))) if n else 0
    n_val = max(1, int(round(n * 0.20))) if n >= 3 else max(0, n - n_train)
    if n_train + n_val >= n and n > 1:
        n_val = max(0, n - n_train - 1)
    split = {}
    for idx, aoi in enumerate(shuffled):
        if idx < n_train:
            split[aoi] = "train"
        elif idx < n_train + n_val:
            split[aoi] = "val"
        else:
            split[aoi] = "test"
    return split


def temporal_pairs(months: list[int], gaps: Iterable[int]) -> list[tuple[int, int, int]]:
    out = []
    month_to_index = {m: idx for idx, m in enumerate(months)}
    for idx, month in enumerate(months):
        for gap in gaps:
            target_idx = idx + gap
            if target_idx < len(months):
                out.append((month, months[target_idx], gap))
    return out


def valid_image_mask(image_a: np.ndarray, image_b: np.ndarray) -> np.ndarray:
    valid_a = np.asarray(image_a).sum(axis=2) > 0
    valid_b = np.asarray(image_b).sum(axis=2) > 0
    return valid_a & valid_b


def iter_patch_windows(height: int, width: int, patch_size: int, stride: int) -> Iterable[tuple[int, int]]:
    if height < patch_size or width < patch_size:
        return
    ys = list(range(0, height - patch_size + 1, stride))
    xs = list(range(0, width - patch_size + 1, stride))
    if ys[-1] != height - patch_size:
        ys.append(height - patch_size)
    if xs[-1] != width - patch_size:
        xs.append(width - patch_size)
    for y in ys:
        for x in xs:
            yield y, x


def save_patch(
    out_root: Path,
    split: str,
    patch_id: str,
    image_a: np.ndarray,
    image_b: np.ndarray,
    label: np.ndarray,
    ignore: np.ndarray,
) -> dict[str, str]:
    filename = f"{patch_id}.png"
    rel_a = Path(split) / "A" / filename
    rel_b = Path(split) / "B" / filename
    rel_l = Path(split) / "label" / filename
    rel_i = Path(split) / "ignore" / filename
    write_rgb(out_root / rel_a, image_a)
    write_rgb(out_root / rel_b, image_b)
    write_mask(out_root / rel_l, label)
    write_mask(out_root / rel_i, ignore)
    return {
        "image_a": rel_a.as_posix(),
        "image_b": rel_b.as_posix(),
        "label": rel_l.as_posix(),
        "ignore": rel_i.as_posix(),
        "filename": filename,
    }


def build_pair_patches(
    args: argparse.Namespace,
    out_root: Path,
    split: str,
    pair_type: str,
    aoi: str,
    month_a: int,
    month_b: int,
    gap: int,
    image_a_path: Path,
    image_b_path: Path,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> list[dict[str, object]]:
    image_a = read_rgb(image_a_path)
    image_b = read_rgb(image_b_path)
    if image_a.shape[:2] != image_b.shape[:2]:
        raise ValueError(f"Image shape mismatch for {aoi}: {image_a_path} vs {image_b_path}")
    if mask_a.shape != image_a.shape[:2] or mask_b.shape != image_a.shape[:2]:
        raise ValueError(f"Mask shape mismatch for {aoi}: {image_a_path}")

    raw_change = np.logical_xor(mask_a, mask_b)
    cleaned_change = remove_small_components(raw_change, args.min_component_size)
    valid_full = valid_image_mask(image_a, image_b)

    rows: list[dict[str, object]] = []
    saved = 0
    patch_area = float(args.patch_size * args.patch_size)
    for y, x in iter_patch_windows(image_a.shape[0], image_a.shape[1], args.patch_size, args.stride):
        sl_y = slice(y, y + args.patch_size)
        sl_x = slice(x, x + args.patch_size)
        valid_patch = valid_full[sl_y, sl_x]
        if valid_patch.mean() < args.min_valid_ratio:
            continue

        raw_patch = raw_change[sl_y, sl_x]
        clean_patch = cleaned_change[sl_y, sl_x]
        change_pixels = int(clean_patch.sum())
        change_ratio = change_pixels / patch_area
        if pair_type == "nochange":
            if change_ratio > args.nochange_max_ratio:
                continue
            label_patch = np.zeros_like(clean_patch, dtype=bool)
            ignore_patch = dilate_mask(raw_patch, args.ignore_radius_nochange)
            qms_valid = valid_patch & ~ignore_patch
            target_split = split if split in {"train", "val"} else "test_nochange"
        else:
            if not (args.change_min_ratio <= change_ratio <= args.change_max_ratio):
                continue
            if change_pixels < args.min_change_pixels:
                continue
            label_patch = clean_patch
            ignore_patch = np.zeros_like(clean_patch, dtype=bool)
            qms_valid = valid_patch & ~dilate_mask(clean_patch, args.qms_ignore_radius_change)
            target_split = split if split in {"train", "val"} else "test_change"

        patch_id = sanitize_id(f"{aoi}__m{month_a}_m{month_b}__g{gap}__{pair_type}__y{y}_x{x}")
        img_a_patch = image_a[sl_y, sl_x]
        img_b_patch = image_b[sl_y, sl_x]
        paths = save_patch(out_root, target_split, patch_id, img_a_patch, img_b_patch, label_patch, ignore_patch)
        qms_raw, qms_parts = compute_qms(img_a_patch, img_b_patch, qms_valid)
        rows.append(
            {
                "patch_id": patch_id,
                "split": target_split,
                "pair_type": pair_type,
                "aoi": aoi,
                "month_t": month_a,
                "month_t2": month_b,
                "gap": gap,
                "y": y,
                "x": x,
                "change_pixels": change_pixels,
                "change_ratio": change_ratio,
                "valid_ratio": float(valid_patch.mean()),
                "qms_raw": qms_raw,
                "qms_subset": "",
                **qms_parts,
                **paths,
            }
        )
        saved += 1
        if args.limit_patches_per_pair > 0 and saved >= args.limit_patches_per_pair:
            break
    return rows


def assign_qms_subsets(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Assign QMS subsets using thresholds fitted only on the train split."""

    thresholds: dict[str, dict[str, float]] = {}
    for pair_type in ["nochange", "change"]:
        train_values = np.array(
            [float(row["qms_raw"]) for row in rows if row["split"] == "train" and row["pair_type"] == pair_type],
            dtype=np.float64,
        )
        if train_values.size == 0:
            continue
        lo = float(np.quantile(train_values, 0.30))
        hi = float(np.quantile(train_values, 0.70))
        thresholds[pair_type] = {"low_qm_max": lo, "high_qm_min": hi}
        for row in rows:
            if row["pair_type"] != pair_type:
                continue
            if row["split"] == "train":
                row["qms_subset"] = ""
                continue
            value = float(row["qms_raw"])
            if value <= lo:
                row["qms_subset"] = "low_qm"
            elif value >= hi:
                row["qms_subset"] = "high_qm"
            else:
                row["qms_subset"] = "mid_qm"
    return thresholds


def write_metadata(out_root: Path, rows: list[dict[str, object]]) -> None:
    thresholds = assign_qms_subsets(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "qms_thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "patch_id",
        "split",
        "pair_type",
        "qms_subset",
        "aoi",
        "month_t",
        "month_t2",
        "gap",
        "change_ratio",
        "change_pixels",
        "qms_raw",
        "image_a",
        "image_b",
        "label",
        "ignore",
        "filename",
    ]
    fieldnames = [f for f in preferred if f in fieldnames] + [f for f in fieldnames if f not in preferred]
    with (out_root / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not args.data_root.exists():
        raise FileNotFoundError(f"{args.data_root}\n\n{DOWNLOAD_HINT}")
    if args.out_root.exists() and not args.force and any(args.out_root.iterdir()):
        raise FileExistsError(f"{args.out_root} already exists and is not empty. Use --force to append/overwrite files.")
    args.out_root.mkdir(parents=True, exist_ok=True)

    records = discover_monthly_records(args.data_root)
    if not records:
        raise RuntimeError(f"No AOIs with matched monthly images and labels were discovered under {args.data_root}.\n\n{DOWNLOAD_HINT}")

    aoi_splits = assign_aoi_splits(sorted(records), args.seed)
    selected_aois = sorted(records)
    if args.limit_aois > 0:
        selected_aois = selected_aois[: args.limit_aois]

    pixel_csv = args.pixel_csv or (args.data_root / "csvs" / "sn7_train_ground_truth_pix.csv")
    wanted_filenames: set[str] = set()
    for aoi in selected_aois:
        for image_path in records[aoi]["images"].values():
            wanted_filenames.add(monthly_filename_key(image_path))
    pixel_polygons = load_pixel_polygons_from_csv(pixel_csv, wanted_filenames) if pixel_csv.exists() else {}
    csv_label_hits = sum(1 for value in pixel_polygons.values() if value)
    if pixel_csv.exists():
        print(f"Loaded pixel-space polygons for {csv_label_hits}/{len(wanted_filenames)} monthly images from {pixel_csv}")
    else:
        print(f"Pixel CSV not found at {pixel_csv}; falling back to GeoJSON/raster labels.")

    nochange_gaps = parse_int_list(args.nochange_gaps)
    change_gaps = parse_int_list(args.change_gaps)
    all_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, str]] = []

    for aoi in selected_aois:
        split = aoi_splits[aoi]
        months = sorted(set(records[aoi]["images"]).intersection(records[aoi]["labels"]))
        if len(months) < 2:
            continue
        split_rows.append({"aoi": aoi, "split": split, "n_months": str(len(months))})

        masks: dict[int, np.ndarray] = {}
        for month in months:
            image_path = records[aoi]["images"][month]
            shape_hw = read_rgb(image_path).shape[:2]
            filename_key = monthly_filename_key(image_path)
            if pixel_polygons.get(filename_key):
                masks[month] = rasterize_pixel_wkts(pixel_polygons[filename_key], shape_hw)
            else:
                masks[month] = read_or_rasterize_label(records[aoi]["labels"][month], image_path, shape_hw)

        pair_specs = [
            ("nochange", temporal_pairs(months, nochange_gaps)),
            ("change", temporal_pairs(months, change_gaps)),
        ]
        for pair_type, pairs in pair_specs:
            if args.limit_pairs_per_aoi > 0:
                pairs = pairs[: args.limit_pairs_per_aoi]
            for month_a, month_b, gap in pairs:
                rows = build_pair_patches(
                    args=args,
                    out_root=args.out_root,
                    split=split,
                    pair_type=pair_type,
                    aoi=aoi,
                    month_a=month_a,
                    month_b=month_b,
                    gap=gap,
                    image_a_path=records[aoi]["images"][month_a],
                    image_b_path=records[aoi]["images"][month_b],
                    mask_a=masks[month_a],
                    mask_b=masks[month_b],
                )
                all_rows.extend(rows)
                print(f"{aoi} {split} {pair_type} {month_a}->{month_b}: {len(rows)} patches")

    write_metadata(args.out_root, all_rows)
    with (args.out_root / "aoi_split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["aoi", "split", "n_months"])
        writer.writeheader()
        writer.writerows(split_rows)

    summary: dict[tuple[str, str], int] = defaultdict(int)
    for row in all_rows:
        summary[(str(row["split"]), str(row["pair_type"]))] += 1
    print("Prepared SpaceNet7 natural quality-mismatch dataset:")
    for (split, pair_type), count in sorted(summary.items()):
        print(f"  {split:14s} {pair_type:8s}: {count}")
    print(f"Metadata: {args.out_root / 'metadata.csv'}")


if __name__ == "__main__":
    main()
