#!/usr/bin/env python
"""Evaluate saved probability maps under D-LCA diagnostic metrics."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geolast.metrics import binary_metrics, delta_fp_out, fp_outside_gt, ncr_auc, nuisance_change_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prob-dir", required=True, type=Path, help="Directory of degraded-pair probability maps.")
    parser.add_argument("--label-dir", required=True, type=Path, help="Directory of binary labels.")
    parser.add_argument("--normal-prob-dir", type=Path, default=None, help="Optional normal-pair probabilities for Delta FP-out.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ignore-radius", type=int, default=3)
    parser.add_argument("--task", choices=["normal", "no_change", "real_change"], default="real_change")
    parser.add_argument("--output-csv", required=True, type=Path)
    return parser.parse_args()


def read_prob(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return np.asarray(arr, dtype=np.float32).squeeze()


def read_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127


def main() -> None:
    args = parse_args()
    rows = []
    totals = {"tp": 0.0, "fp": 0.0, "fn": 0.0}
    thresholds = [round(x / 10, 1) for x in range(1, 10)]

    names = sorted(p.name for p in args.prob_dir.iterdir() if p.suffix.lower() in {".npy", ".png", ".tif", ".tiff"})
    for name in names:
        prob = read_prob(args.prob_dir / name)
        label_name = Path(name).with_suffix(".png").name
        label = read_mask(args.label_dir / label_name)
        pred = prob >= args.threshold

        row: dict[str, float | str] = {"name": name}
        if args.task == "no_change":
            row["ncr"] = nuisance_change_response(prob, threshold=args.threshold)
            row["ncr_auc"] = ncr_auc(prob, thresholds)
        else:
            metrics = binary_metrics(pred, label)
            row.update(metrics)
            row["fp_out"] = fp_outside_gt(pred, label, ignore_radius=args.ignore_radius)
            if args.normal_prob_dir is not None:
                normal_prob = read_prob(args.normal_prob_dir / name)
                normal_pred = normal_prob >= args.threshold
                row["delta_fp_out"] = delta_fp_out(pred, normal_pred, label, ignore_radius=args.ignore_radius)
        rows.append(row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
