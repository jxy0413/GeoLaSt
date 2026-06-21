#!/usr/bin/env python
"""Create controlled D-LCA diagnostic pairs from a BCD-style dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geolast.degradations import get_degradation
from geolast.io import read_binary_mask, read_rgb, write_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-a-dir", required=True, type=Path, help="Directory of T1 images.")
    parser.add_argument("--image-b-dir", required=True, type=Path, help="Directory of T2 images.")
    parser.add_argument("--label-dir", required=True, type=Path, help="Directory of binary labels.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--degradation", default="motion_blur")
    parser.add_argument("--strength", default="len9_angle45")
    parser.add_argument("--mode", choices=["same", "no_change", "real_change"], default="no_change")
    parser.add_argument("--target", choices=["T1", "T2"], default="T2", help="Target temporal image for real-change degradation.")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def save_label(path: Path, mask) -> None:
    from PIL import Image
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.asarray(mask) > 0).astype("uint8") * 255).save(path)


def main() -> None:
    args = parse_args()
    names = sorted(p.name for p in args.image_a_dir.iterdir() if p.is_file())
    if args.limit > 0:
        names = names[: args.limit]
    degradation = get_degradation(args.degradation, args.strength)

    out_a = args.output_dir / "A"
    out_b = args.output_dir / "B"
    out_l = args.output_dir / "label"

    for name in tqdm(names, desc=f"building {args.mode} pairs"):
        image_a = read_rgb(args.image_a_dir / name)
        image_b = read_rgb(args.image_b_dir / name)
        label = read_binary_mask(args.label_dir / name)

        if args.mode == "same":
            write_rgb(out_a / name, image_a)
            write_rgb(out_b / name, image_a)
            save_label(out_l / name, label * 0)
        elif args.mode == "no_change":
            base = image_b if args.target == "T2" else image_a
            write_rgb(out_a / name, degradation(base))
            write_rgb(out_b / name, base)
            save_label(out_l / name, label * 0)
        else:
            write_rgb(out_a / name, degradation(image_a) if args.target == "T1" else image_a)
            write_rgb(out_b / name, degradation(image_b) if args.target == "T2" else image_b)
            save_label(out_l / name, label)

    print(f"Wrote diagnostic pairs to {args.output_dir}")


if __name__ == "__main__":
    main()
