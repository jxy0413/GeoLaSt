#!/usr/bin/env python
"""Create compact publication-style plots from result CSV files."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


COLORS = {
    "BIT": "#2F6FAE",
    "GeoLaSt-B": "#3BAA9A",
    "Baseline": "#8793A1",
    "Ours": "#3BAA9A",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--x", default="model")
    parser.add_argument("--y", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", default="")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    rows = read_rows(args.csv)
    fig, axes = plt.subplots(1, len(args.y), figsize=(3.0 * len(args.y), 2.4), squeeze=False)
    for ax, metric in zip(axes[0], args.y):
        labels = [str(row[args.x]) for row in rows]
        values = [float(row[metric]) for row in rows]
        colors = [COLORS.get(label, "#6B7280") for label in labels]
        ax.bar(labels, values, color=colors, width=0.64)
        ax.set_title(metric, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#DDE3EA", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    if args.title:
        fig.suptitle(args.title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    if args.output.suffix.lower() != ".pdf":
        fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    if args.output.suffix.lower() != ".svg":
        fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Wrote figure to {args.output}")


if __name__ == "__main__":
    main()
