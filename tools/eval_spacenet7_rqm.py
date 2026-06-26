#!/usr/bin/env python
"""Evaluate natural SpaceNet7 quality-mismatch predictions.

No synthetic degradation is applied here. The script consumes probability maps
saved by models and the metadata produced by prepare_spacenet7_rqm.py.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spacenet7_qm_utils import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    binary_counts,
    dilate_mask,
    find_prediction_path,
    fp_outside_gt,
    format_float,
    metrics_from_counts,
    ncr,
    parse_thresholds,
    percentile_ci,
    read_mask,
    read_probability,
    scr,
    spearmanr,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("outputs/spacenet7_rqm/data"))
    parser.add_argument("--pred-root", type=Path, default=Path("outputs/spacenet7_rqm/predictions"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/spacenet7_rqm/results"))
    parser.add_argument("--threshold-mode", choices=["val_best_f1", "fixed"], default="val_best_f1")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--models", nargs="*", default=None, help="Model directory names under --pred-root. Defaults to all subdirs.")
    parser.add_argument("--reference-model", default="BIT")
    parser.add_argument("--compared-model", default="GeoLaSt-B")
    parser.add_argument("--ignore-radius", type=int, default=5)
    parser.add_argument("--high-conf-threshold", type=float, default=0.7)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260621)
    return parser.parse_args()


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def infer_models(pred_root: Path, explicit: Sequence[str] | None) -> list[str]:
    if explicit:
        return list(explicit)
    if not pred_root.exists():
        return []
    return sorted([p.name for p in pred_root.iterdir() if p.is_dir()])


def load_prob_for_row(pred_root: Path, model: str, row: dict[str, str]) -> np.ndarray | None:
    pred_path = find_prediction_path(pred_root, model, row["split"], row["patch_id"], row["filename"])
    if pred_path is None:
        return None
    return read_probability(pred_path)


def valid_mask_for_row(data_root: Path, row: dict[str, str]) -> np.ndarray:
    ignore_path = data_root / row.get("ignore", "")
    label = read_mask(data_root / row["label"])
    valid = np.ones_like(label, dtype=bool)
    if ignore_path.exists():
        valid &= ~read_mask(ignore_path)
    return valid


def aggregate_val_f1(data_root: Path, pred_root: Path, rows: list[dict[str, str]], model: str, threshold: float) -> float:
    counts = [0, 0, 0, 0]
    for row in rows:
        if row["split"] != "val":
            continue
        prob = load_prob_for_row(pred_root, model, row)
        if prob is None:
            continue
        label = read_mask(data_root / row["label"])
        valid = valid_mask_for_row(data_root, row)
        tp, fp, tn, fn = binary_counts(prob >= threshold, label, valid)
        counts[0] += tp
        counts[1] += fp
        counts[2] += tn
        counts[3] += fn
    if sum(counts) == 0:
        return float("nan")
    return metrics_from_counts(*counts)["f1"]


def aggregate_val_recall(data_root: Path, pred_root: Path, rows: list[dict[str, str]], model: str, threshold: float) -> float:
    counts = [0, 0, 0, 0]
    for row in rows:
        if row["split"] != "val":
            continue
        prob = load_prob_for_row(pred_root, model, row)
        if prob is None:
            continue
        label = read_mask(data_root / row["label"])
        valid = valid_mask_for_row(data_root, row)
        tp, fp, tn, fn = binary_counts(prob >= threshold, label, valid)
        counts[0] += tp
        counts[1] += fp
        counts[2] += tn
        counts[3] += fn
    if counts[0] + counts[3] == 0:
        return float("nan")
    return counts[0] / (counts[0] + counts[3])


def choose_thresholds(
    data_root: Path,
    pred_root: Path,
    rows: list[dict[str, str]],
    models: list[str],
    thresholds: list[float],
    mode: str,
    fixed_threshold: float,
) -> dict[str, float]:
    chosen = {}
    for model in models:
        if mode == "fixed":
            chosen[model] = fixed_threshold
            continue
        scores = [(threshold, aggregate_val_f1(data_root, pred_root, rows, model, threshold)) for threshold in thresholds]
        scores = [(t, s) for t, s in scores if np.isfinite(s)]
        chosen[model] = max(scores, key=lambda x: (x[1], -abs(x[0] - 0.5)))[0] if scores else fixed_threshold
    return chosen


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_nochange(
    data_root: Path,
    pred_root: Path,
    rows: list[dict[str, str]],
    models: list[str],
    thresholds: list[float],
    chosen: dict[str, float],
) -> tuple[list[dict[str, object]], dict[tuple[str, str], list[dict[str, float]]]]:
    out_rows: list[dict[str, object]] = []
    patch_metrics: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    groups = [("all", None), ("high_qm", "high_qm"), ("low_qm", "low_qm")]

    nochange_rows = [row for row in rows if row["split"] == "test_nochange"]
    for subset_name, subset_value in groups:
        subset_rows = [row for row in nochange_rows if subset_value is None or row.get("qms_subset") == subset_value]
        for model in models:
            threshold = chosen[model]
            total_pred = 0
            total_valid = 0
            total_scr_sum = 0.0
            total_scr_pixels = 0
            auc_values = []
            missing = 0
            for row in subset_rows:
                prob = load_prob_for_row(pred_root, model, row)
                if prob is None:
                    missing += 1
                    continue
                valid = valid_mask_for_row(data_root, row)
                ncr_value, pred_count, valid_count = ncr(prob, threshold, valid)
                total_pred += pred_count
                total_valid += valid_count
                total_scr_sum += float(prob[valid].sum()) if valid.any() else 0.0
                total_scr_pixels += int(valid.sum())
                per_auc = float(np.mean([ncr(prob, t, valid)[0] for t in thresholds]))
                auc_values.append(per_auc)
                patch_metrics[(model, "nochange")].append(
                    {
                        "patch_id": row["patch_id"],
                        "qms_raw": float(row["qms_raw"]),
                        "real_ncr": ncr_value,
                        "real_ncr_auc": per_auc,
                    }
                )
            real_ncr = total_pred / total_valid if total_valid else float("nan")
            out_rows.append(
                {
                    "setting": "natural_nochange",
                    "subset": subset_name,
                    "model": model,
                    "tau": threshold,
                    "n": len(subset_rows),
                    "missing_predictions": missing,
                    "real_ncr": real_ncr,
                    "real_ncr_auc": float(np.mean(auc_values)) if auc_values else float("nan"),
                    "scr": total_scr_sum / total_scr_pixels if total_scr_pixels else float("nan"),
                }
            )
    return out_rows, patch_metrics


def summarize_change(
    data_root: Path,
    pred_root: Path,
    rows: list[dict[str, str]],
    models: list[str],
    chosen: dict[str, float],
    ignore_radius: int,
    high_conf_threshold: float,
) -> tuple[list[dict[str, object]], dict[tuple[str, str], list[dict[str, float]]]]:
    out_rows: list[dict[str, object]] = []
    patch_metrics: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    groups = [("all", None), ("high_qm", "high_qm"), ("low_qm", "low_qm")]

    change_rows = [row for row in rows if row["split"] == "test_change"]
    for subset_name, subset_value in groups:
        subset_rows = [row for row in change_rows if subset_value is None or row.get("qms_subset") == subset_value]
        for model in models:
            threshold = chosen[model]
            counts = [0, 0, 0, 0]
            fp_sum = 0
            fp_den = 0
            high_fp_sum = 0
            missing = 0
            for row in subset_rows:
                prob = load_prob_for_row(pred_root, model, row)
                if prob is None:
                    missing += 1
                    continue
                label = read_mask(data_root / row["label"])
                valid = valid_mask_for_row(data_root, row)
                pred = prob >= threshold
                tp, fp, tn, fn = binary_counts(pred, label, valid)
                counts[0] += tp
                counts[1] += fp
                counts[2] += tn
                counts[3] += fn
                fp_out, fp_count, fp_count_den = fp_outside_gt(pred, label, ignore_radius, valid)
                high_pred = prob >= high_conf_threshold
                _, high_fp_count, _ = fp_outside_gt(high_pred, label, ignore_radius, valid)
                fp_sum += fp_count
                fp_den += fp_count_den
                high_fp_sum += high_fp_count
                patch_metrics[(model, "change")].append(
                    {
                        "patch_id": row["patch_id"],
                        "qms_raw": float(row["qms_raw"]),
                        "fp_out": fp_out,
                        "f1": metrics_from_counts(tp, fp, tn, fn)["f1"],
                        "recall": metrics_from_counts(tp, fp, tn, fn)["recall"],
                    }
                )
            metrics = metrics_from_counts(*counts)
            out_rows.append(
                {
                    "setting": "natural_change",
                    "subset": subset_name,
                    "model": model,
                    "tau": threshold,
                    "n": len(subset_rows),
                    "missing_predictions": missing,
                    **metrics,
                    "fp_out": fp_sum / fp_den if fp_den else float("nan"),
                    "high_conf_fp_out": high_fp_sum / fp_den if fp_den else float("nan"),
                }
            )
    return out_rows, patch_metrics


def correlation_rows(patch_metrics: dict[tuple[str, str], list[dict[str, float]]]) -> list[dict[str, object]]:
    rows = []
    for (model, pair_type), metrics in sorted(patch_metrics.items()):
        if pair_type == "nochange":
            y_key = "real_ncr"
            auc_key = "real_ncr_auc"
            rows.append(
                {
                    "model": model,
                    "pair_type": pair_type,
                    "metric": "QMS-RealNCR",
                    "rho": spearmanr([m["qms_raw"] for m in metrics], [m[y_key] for m in metrics]),
                    "n": len(metrics),
                }
            )
            rows.append(
                {
                    "model": model,
                    "pair_type": pair_type,
                    "metric": "QMS-RealTA-NCR",
                    "rho": spearmanr([m["qms_raw"] for m in metrics], [m[auc_key] for m in metrics]),
                    "n": len(metrics),
                }
            )
        else:
            rows.append(
                {
                    "model": model,
                    "pair_type": pair_type,
                    "metric": "QMS-FP-out",
                    "rho": spearmanr([m["qms_raw"] for m in metrics], [m["fp_out"] for m in metrics]),
                    "n": len(metrics),
                }
            )
    return rows


def paired_bootstrap(
    patch_metrics: dict[tuple[str, str], list[dict[str, float]]],
    reference: str,
    compared: str,
    n_boot: int,
    seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    out_rows: list[dict[str, object]] = []
    specs = [
        ("nochange", "real_ncr", "GeoLaSt-B - BIT Real-NCR"),
        ("change", "f1", "GeoLaSt-B - BIT F1"),
        ("change", "recall", "GeoLaSt-B - BIT Recall"),
        ("change", "fp_out", "GeoLaSt-B - BIT FP-out"),
    ]
    for pair_type, metric, label in specs:
        ref = {m["patch_id"]: m[metric] for m in patch_metrics.get((reference, pair_type), []) if metric in m}
        cmp = {m["patch_id"]: m[metric] for m in patch_metrics.get((compared, pair_type), []) if metric in m}
        common = sorted(set(ref).intersection(cmp))
        if not common:
            out_rows.append({"comparison": label, "pair_type": pair_type, "metric": metric, "n": 0})
            continue
        diffs = np.array([cmp[k] - ref[k] for k in common], dtype=np.float64)
        boot = []
        for _ in range(n_boot):
            sample = rng.choice(diffs, size=len(diffs), replace=True)
            boot.append(float(sample.mean()))
        ci_low, ci_high = percentile_ci(boot)
        out_rows.append(
            {
                "comparison": label,
                "pair_type": pair_type,
                "metric": metric,
                "n": len(common),
                "mean_diff": float(diffs.mean()),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
        )
    return out_rows


def make_threshold_fairness(
    data_root: Path,
    pred_root: Path,
    rows: list[dict[str, str]],
    reference: str,
    compared: str,
    thresholds: list[float],
    val_best: dict[str, float],
) -> list[dict[str, object]]:
    if reference not in val_best or compared not in val_best:
        return []
    settings = [
        ("fixed_0.5", 0.5, 0.5),
        ("val_best_f1", val_best[reference], val_best[compared]),
    ]
    ref_recall = aggregate_val_recall(data_root, pred_root, rows, reference, 0.5)
    recall_candidates = [(t, aggregate_val_recall(data_root, pred_root, rows, compared, t)) for t in thresholds]
    recall_candidates = [(t, r) for t, r in recall_candidates if np.isfinite(r)]
    if np.isfinite(ref_recall) and recall_candidates:
        matched_t, _ = min(recall_candidates, key=lambda item: abs(item[1] - ref_recall))
        settings.append(("matched_recall", 0.5, matched_t))

    out = []
    for name, ref_t, cmp_t in settings:
        chosen = {reference: ref_t, compared: cmp_t}
        no_rows, no_metrics = summarize_nochange(data_root, pred_root, rows, [reference, compared], thresholds, chosen)
        ch_rows, ch_metrics = summarize_change(data_root, pred_root, rows, [reference, compared], chosen, 5, 0.7)
        ref_no = next((r for r in no_rows if r["model"] == reference and r["subset"] == "all"), None)
        cmp_no = next((r for r in no_rows if r["model"] == compared and r["subset"] == "all"), None)
        ref_ch = next((r for r in ch_rows if r["model"] == reference and r["subset"] == "all"), None)
        cmp_ch = next((r for r in ch_rows if r["model"] == compared and r["subset"] == "all"), None)
        if ref_no and cmp_no and ref_ch and cmp_ch:
            out.append(
                {
                    "setting": name,
                    "reference_model": reference,
                    "compared_model": compared,
                    "reference_tau": ref_t,
                    "compared_tau": cmp_t,
                    "reference_val_recall": aggregate_val_recall(data_root, pred_root, rows, reference, ref_t),
                    "compared_val_recall": aggregate_val_recall(data_root, pred_root, rows, compared, cmp_t),
                    "real_ncr_reduction": 1.0 - float(cmp_no["real_ncr"]) / float(ref_no["real_ncr"]) if float(ref_no["real_ncr"]) > 0 else float("nan"),
                    "real_ncr_auc_reduction": 1.0 - float(cmp_no["real_ncr_auc"]) / float(ref_no["real_ncr_auc"]) if float(ref_no["real_ncr_auc"]) > 0 else float("nan"),
                    "f1_diff": float(cmp_ch["f1"]) - float(ref_ch["f1"]),
                    "recall_diff": float(cmp_ch["recall"]) - float(ref_ch["recall"]),
                    "fp_out_reduction": 1.0 - float(cmp_ch["fp_out"]) / float(ref_ch["fp_out"]) if float(ref_ch["fp_out"]) > 0 else float("nan"),
                }
            )
    return out


def main() -> None:
    args = parse_args()
    metadata_path = args.data_root / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    rows = read_metadata(metadata_path)
    models = infer_models(args.pred_root, args.models)
    if not models:
        raise RuntimeError(f"No model prediction directories found under {args.pred_root}")

    thresholds = parse_thresholds(args.thresholds) or DEFAULT_THRESHOLDS
    chosen = choose_thresholds(args.data_root, args.pred_root, rows, models, thresholds, args.threshold_mode, args.threshold)
    threshold_rows = [{"model": model, "threshold": threshold, "mode": args.threshold_mode} for model, threshold in chosen.items()]
    write_csv(args.out_root / "thresholds.csv", threshold_rows)

    no_rows, no_patch = summarize_nochange(args.data_root, args.pred_root, rows, models, thresholds, chosen)
    ch_rows, ch_patch = summarize_change(
        args.data_root,
        args.pred_root,
        rows,
        models,
        chosen,
        args.ignore_radius,
        args.high_conf_threshold,
    )
    patch_metrics = defaultdict(list)
    for key, value in no_patch.items():
        patch_metrics[key].extend(value)
    for key, value in ch_patch.items():
        patch_metrics[key].extend(value)

    write_csv(args.out_root / "table_natural_nochange.csv", no_rows)
    write_csv(args.out_root / "table_natural_change.csv", ch_rows)
    write_csv(args.out_root / "table_qms_correlation.csv", correlation_rows(patch_metrics))
    write_csv(
        args.out_root / "table_threshold_fairness.csv",
        make_threshold_fairness(args.data_root, args.pred_root, rows, args.reference_model, args.compared_model, thresholds, chosen),
    )
    write_csv(
        args.out_root / "table_bootstrap_ci.csv",
        paired_bootstrap(patch_metrics, args.reference_model, args.compared_model, args.n_boot, args.seed),
    )

    print(f"Models: {', '.join(models)}")
    print(f"Thresholds: {', '.join(f'{m}={t:.2f}' for m, t in chosen.items())}")
    print(f"Wrote results to {args.out_root}")


if __name__ == "__main__":
    main()
