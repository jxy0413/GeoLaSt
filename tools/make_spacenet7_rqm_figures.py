#!/usr/bin/env python
"""Mine and render SpaceNet7 natural quality-mismatch qualitative candidates."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spacenet7_qm_utils import (  # noqa: E402
    binary_metrics,
    dilate_mask,
    find_prediction_path,
    fp_outside_gt,
    ncr,
    read_mask,
    read_probability,
    read_rgb,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("outputs/spacenet7_rqm/data"))
    parser.add_argument("--pred-root", type=Path, default=Path("outputs/spacenet7_rqm/predictions"))
    parser.add_argument("--results-root", type=Path, default=Path("outputs/spacenet7_rqm/results"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/spacenet7_rqm/figures/candidates"))
    parser.add_argument("--bit-model", default="BIT")
    parser.add_argument("--geo-model", default="GeoLaSt-B")
    parser.add_argument("--threshold-bit", type=float, default=None)
    parser.add_argument("--threshold-geo", type=float, default=None)
    parser.add_argument("--ignore-radius", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_thresholds(results_root: Path, bit_model: str, geo_model: str) -> tuple[float, float]:
    path = results_root / "thresholds.csv"
    thresholds = {bit_model: 0.5, geo_model: 0.5}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("model") in thresholds:
                    thresholds[row["model"]] = float(row["threshold"])
    return thresholds[bit_model], thresholds[geo_model]


def load_prob(pred_root: Path, model: str, row: dict[str, str]) -> np.ndarray | None:
    path = find_prediction_path(pred_root, model, row["split"], row["patch_id"], row["filename"])
    return None if path is None else read_probability(path)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    out = image.astype(np.float32).copy()
    color_arr = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + color_arr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def gt_overlay(image: np.ndarray, label: np.ndarray) -> np.ndarray:
    return overlay_mask(image, label, (42, 170, 95), 0.40)


def error_overlay(image: np.ndarray, label: np.ndarray, pred: np.ndarray, ignore_radius: int) -> np.ndarray:
    label_plus = dilate_mask(label, ignore_radius)
    tp = pred & label
    fp = pred & ~label_plus
    fn = (~pred) & label
    out = image.copy()
    out = overlay_mask(out, fn, (160, 160, 160), 0.45)
    out = overlay_mask(out, tp, (42, 170, 95), 0.45)
    out = overlay_mask(out, fp, (210, 55, 45), 0.55)
    return out


def removed_fp_overlay(image: np.ndarray, label: np.ndarray, bit_pred: np.ndarray, geo_pred: np.ndarray, ignore_radius: int) -> np.ndarray:
    outside = ~dilate_mask(label, ignore_radius)
    removed = bit_pred & ~geo_pred & outside
    return overlay_mask(image, removed, (112, 76, 175), 0.62)


def score_row(
    data_root: Path,
    pred_root: Path,
    row: dict[str, str],
    bit_model: str,
    geo_model: str,
    tau_bit: float,
    tau_geo: float,
    ignore_radius: int,
) -> dict[str, object] | None:
    bit_prob = load_prob(pred_root, bit_model, row)
    geo_prob = load_prob(pred_root, geo_model, row)
    if bit_prob is None or geo_prob is None:
        return None
    label = read_mask(data_root / row["label"])
    bit_pred = bit_prob >= tau_bit
    geo_pred = geo_prob >= tau_geo
    if row["split"] == "test_nochange":
        bit_ncr = ncr(bit_prob, tau_bit)[0]
        geo_ncr = ncr(geo_prob, tau_geo)[0]
        score = bit_ncr - geo_ncr
        return {
            "patch_id": row["patch_id"],
            "split": row["split"],
            "pair_type": row["pair_type"],
            "score": score,
            "bit_ncr": bit_ncr,
            "geo_ncr": geo_ncr,
            "qms_raw": float(row["qms_raw"]),
        }
    bit_fp = fp_outside_gt(bit_pred, label, ignore_radius)[0]
    geo_fp = fp_outside_gt(geo_pred, label, ignore_radius)[0]
    bit_recall = binary_metrics(bit_pred, label)["recall"]
    geo_recall = binary_metrics(geo_pred, label)["recall"]
    score = (bit_fp - geo_fp) + 0.25 * max(geo_recall - max(bit_recall - 0.03, 0.0), 0.0)
    return {
        "patch_id": row["patch_id"],
        "split": row["split"],
        "pair_type": row["pair_type"],
        "score": score,
        "bit_fp_out": bit_fp,
        "geo_fp_out": geo_fp,
        "bit_recall": bit_recall,
        "geo_recall": geo_recall,
        "qms_raw": float(row["qms_raw"]),
    }


def render_candidate(
    data_root: Path,
    pred_root: Path,
    row: dict[str, str],
    bit_model: str,
    geo_model: str,
    tau_bit: float,
    tau_geo: float,
    ignore_radius: int,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    image_a = read_rgb(data_root / row["image_a"])
    image_b = read_rgb(data_root / row["image_b"])
    label = read_mask(data_root / row["label"])
    bit_prob = load_prob(pred_root, bit_model, row)
    geo_prob = load_prob(pred_root, geo_model, row)
    if bit_prob is None or geo_prob is None:
        return
    bit_pred = bit_prob >= tau_bit
    geo_pred = geo_prob >= tau_geo

    panels = [
        ("T1 monthly image", image_a),
        ("T2 monthly image", image_b),
        ("GT change", gt_overlay(image_b, label)),
        ("BIT error", error_overlay(image_b, label, bit_pred, ignore_radius)),
        ("GeoLaSt-B error", error_overlay(image_b, label, geo_pred, ignore_radius)),
        ("removed FP", removed_fp_overlay(image_b, label, bit_pred, geo_pred, ignore_radius)),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(14.5, 2.7), dpi=220)
    for ax, (title, panel) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=8, pad=4)
        ax.set_axis_off()
    title = (
        f"{row['pair_type']} | {row['aoi']} | months {row['month_t']}->{row['month_t2']} | "
        f"QMS={float(row['qms_raw']):.3f}"
    )
    fig.suptitle(title, fontsize=9, y=1.02)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.03, wspace=0.03)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    metadata = read_metadata(args.data_root / "metadata.csv")
    tau_bit, tau_geo = read_thresholds(args.results_root, args.bit_model, args.geo_model)
    if args.threshold_bit is not None:
        tau_bit = args.threshold_bit
    if args.threshold_geo is not None:
        tau_geo = args.threshold_geo

    scored: list[dict[str, object]] = []
    row_by_id = {row["patch_id"]: row for row in metadata}
    for row in metadata:
        if row["split"] not in {"test_nochange", "test_change"}:
            continue
        if row.get("qms_subset") not in {"high_qm", ""} and row["split"] in {"test_nochange", "test_change"}:
            continue
        score = score_row(args.data_root, args.pred_root, row, args.bit_model, args.geo_model, tau_bit, tau_geo, args.ignore_radius)
        if score is not None:
            scored.append(score)

    nochange = sorted([s for s in scored if s["split"] == "test_nochange"], key=lambda x: float(x["score"]), reverse=True)[: args.top_k]
    change = sorted([s for s in scored if s["split"] == "test_change"], key=lambda x: float(x["score"]), reverse=True)[: args.top_k]
    args.out_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_root / "candidate_scores.csv", nochange + change)

    for prefix, candidates in [("nochange", nochange), ("change", change)]:
        for idx, score in enumerate(candidates, start=1):
            row = row_by_id[str(score["patch_id"])]
            out_path = args.out_root / f"{prefix}_{idx:02d}_{row['patch_id']}.png"
            render_candidate(args.data_root, args.pred_root, row, args.bit_model, args.geo_model, tau_bit, tau_geo, args.ignore_radius, out_path)

    print(f"Rendered {len(nochange)} no-change and {len(change)} change candidates to {args.out_root}")


if __name__ == "__main__":
    main()
