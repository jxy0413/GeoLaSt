#!/usr/bin/env python
"""Build the manuscript SpaceNet7-RQM natural quality-mismatch table.

The table is intentionally not a generic SpaceNet7 SOTA comparison. It reads
the natural evaluation CSV files produced by eval_spacenet7_rqm.py and
extracts only the columns needed to answer whether quality mismatch increases
pseudo-change and whether reliability-aware aggregation improves over the
corresponding baseline without a synthetic clean reference.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


DEFAULT_MODEL_SPECS = [
    "BIT",
    "BIT-legacy=BIT",
    "BIT-degpair=BIT + degraded-pair training",
    "BIT-loss-only=BIT + degraded-pair training",
    "Loss-only=BIT + degraded-pair training",
    "GeoLaSt-B",
    "LWGANet",
    "LWGANet-GeoLaSt-B=LWGANet + GeoLaSt-B",
    "GeoLaSt-B-LWGANet=LWGANet + GeoLaSt-B",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("outputs/spacenet7_rqm/results"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/spacenet7_rqm/paper_assets"))
    parser.add_argument(
        "--models",
        nargs="*",
        default=DEFAULT_MODEL_SPECS,
        help="Model order. Use raw_name=display_name to rename table rows.",
    )
    parser.add_argument("--csv-name", default="table_sn7_rqm.csv")
    parser.add_argument("--tex-name", default="table_sn7_rqm.tex")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required evaluation file: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_model_specs(specs: list[str]) -> list[tuple[str, str]]:
    parsed = []
    for spec in specs:
        if "=" in spec:
            raw, display = spec.split("=", 1)
            parsed.append((raw.strip(), display.strip()))
        else:
            parsed.append((spec.strip(), spec.strip()))
    return [(raw, display) for raw, display in parsed if raw]


def to_float(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def find_row(rows: list[dict[str, str]], model: str, subset: str) -> dict[str, str] | None:
    return next((row for row in rows if row.get("model") == model and row.get("subset") == subset), None)


def collect_table_rows(
    change_rows: list[dict[str, str]],
    nochange_rows: list[dict[str, str]],
    model_specs: list[tuple[str, str]],
) -> list[dict[str, object]]:
    present_models = {row.get("model", "") for row in change_rows + nochange_rows}
    selected: list[tuple[str, str]] = []
    seen_display = set()
    for raw, display in model_specs:
        if raw in present_models and display not in seen_display:
            selected.append((raw, display))
            seen_display.add(display)
    for model in sorted(present_models):
        if model and model not in {raw for raw, _ in selected}:
            selected.append((model, model))

    out_rows: list[dict[str, object]] = []
    for raw, display in selected:
        all_change = find_row(change_rows, raw, "all")
        high_change = find_row(change_rows, raw, "high_qm")
        low_nochange = find_row(nochange_rows, raw, "low_qm")
        high_nochange = find_row(nochange_rows, raw, "high_qm")
        out_rows.append(
            {
                "raw_model": raw,
                "model": display,
                "all_change_f1": to_float(all_change.get("f1") if all_change else None),
                "high_qm_change_f1": to_float(high_change.get("f1") if high_change else None),
                "high_qm_recall": to_float(high_change.get("recall") if high_change else None),
                "high_qm_fp_out": to_float(high_change.get("fp_out") if high_change else None),
                "low_qm_nochange_ncr_auc": to_float(low_nochange.get("real_ncr_auc") if low_nochange else None),
                "high_qm_nochange_ncr_auc": to_float(high_nochange.get("real_ncr_auc") if high_nochange else None),
                "tau": to_float(all_change.get("tau") if all_change else None),
                "missing_predictions": int(to_float(all_change.get("missing_predictions") if all_change else "0"))
                + int(to_float(high_change.get("missing_predictions") if high_change else "0"))
                + int(to_float(low_nochange.get("missing_predictions") if low_nochange else "0"))
                + int(to_float(high_nochange.get("missing_predictions") if high_nochange else "0")),
            }
        )
    return out_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "raw_model",
        "tau",
        "all_change_f1",
        "high_qm_change_f1",
        "high_qm_recall",
        "high_qm_fp_out",
        "low_qm_nochange_ncr_auc",
        "high_qm_nochange_ncr_auc",
        "missing_predictions",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def best_values(rows: list[dict[str, object]]) -> dict[str, float]:
    directions = {
        "all_change_f1": "max",
        "high_qm_change_f1": "max",
        "high_qm_recall": "max",
        "high_qm_fp_out": "min",
        "low_qm_nochange_ncr_auc": "min",
        "high_qm_nochange_ncr_auc": "min",
    }
    best: dict[str, float] = {}
    for key, direction in directions.items():
        values = [float(row[key]) for row in rows if isinstance(row.get(key), float) and math.isfinite(float(row[key]))]
        if values:
            best[key] = max(values) if direction == "max" else min(values)
    return best


def fmt_cell(value: object, best: float | None = None) -> str:
    if not isinstance(value, float) or not math.isfinite(value):
        return "--"
    text = f"{value:.4f}"
    if best is not None and math.isfinite(best) and abs(value - best) < 5e-7:
        return rf"\textbf{{{text}}}"
    return text


def write_latex(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    best = best_values(rows)
    body = []
    for row in rows:
        body.append(
            " & ".join(
                [
                    latex_escape(str(row["model"])),
                    fmt_cell(row["all_change_f1"], best.get("all_change_f1")),
                    fmt_cell(row["high_qm_change_f1"], best.get("high_qm_change_f1")),
                    fmt_cell(row["high_qm_recall"], best.get("high_qm_recall")),
                    fmt_cell(row["high_qm_fp_out"], best.get("high_qm_fp_out")),
                    fmt_cell(row["low_qm_nochange_ncr_auc"], best.get("low_qm_nochange_ncr_auc")),
                    fmt_cell(row["high_qm_nochange_ncr_auc"], best.get("high_qm_nochange_ncr_auc")),
                ]
            )
            + r" \\"
        )

    tex = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\renewcommand{\arraystretch}{1.08}
\caption{Natural quality-mismatch validation on SpaceNet7-RQM using original monthly pairs without synthetic degradation. QMS is computed from model-independent image-quality cues and is used only for stratification. No-change denotes no annotated building-footprint change, with ignore masks excluding stable-boundary uncertainty and invalid pixels.}
\label{tab:spacenet7_rqm}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
Model &
\makecell{All change\\F1 $\uparrow$} &
\makecell{High-QM change\\F1 $\uparrow$} &
\makecell{High-QM\\Recall $\uparrow$} &
\makecell{High-QM\\FP-out $\downarrow$} &
\makecell{Low-QM no-change\\TA-NCR $\downarrow$} &
\makecell{High-QM no-change\\TA-NCR $\downarrow$} \\
\midrule
"""
    tex += "\n".join(body)
    tex += r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    path.write_text(tex, encoding="utf-8")


def main() -> None:
    args = parse_args()
    change_rows = read_csv(args.results_root / "table_natural_change.csv")
    nochange_rows = read_csv(args.results_root / "table_natural_nochange.csv")
    table_rows = collect_table_rows(change_rows, nochange_rows, parse_model_specs(args.models))
    if not table_rows:
        raise RuntimeError("No matching model rows found in natural evaluation CSV files.")
    write_csv(args.out_root / args.csv_name, table_rows)
    write_latex(args.out_root / args.tex_name, table_rows)
    print(f"Wrote {args.out_root / args.csv_name}")
    print(f"Wrote {args.out_root / args.tex_name}")


if __name__ == "__main__":
    main()

