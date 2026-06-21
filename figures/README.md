# Figure Scripts

Use `tools/plot_paper_tables.py` for compact CSV-backed result plots. Generated
figure outputs belong in `figures/outputs/` and are ignored by Git. Qualitative
figures require RGB images, labels, and prediction overlays generated from local
experiments; those assets are not committed.

Example:

```bash
python tools/plot_paper_tables.py \
  --csv results/table4_ablation.csv \
  --x variant \
  --y normal_f1 rev_ncr_auc real_degraded_f1 delta_fp_out \
  --output figures/outputs/table4_ablation_summary.png
```

Recommended export settings:

- PNG: 600 dpi for manuscript drafting.
- PDF/SVG: vector export for final editing.
- TIFF: generate locally only when required by the journal; do not commit large
  TIFF files to Git.
