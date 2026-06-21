# Reproducing Paper Results

This document maps paper tables and figures to scripts, inputs, and expected
outputs. The repository does not track final table CSV files; regenerate them
locally from checkpoints to avoid stale manuscript artifacts.

## Step 1: Smoke test

```bash
python tools/smoke_test.py
```

## Step 2: Build diagnostic pairs

Use `tools/make_diagnostic_pairs.py` to construct same-image, no-change
degraded, and real-change degraded inputs. Example:

```bash
python tools/make_diagnostic_pairs.py \
  --image-a-dir DATA/LEVIR-CD/test/A \
  --image-b-dir DATA/LEVIR-CD/test/B \
  --label-dir DATA/LEVIR-CD/test/label \
  --output-dir outputs/LEVIR-CD/reverse_t2_motion \
  --mode no_change \
  --target T2 \
  --degradation motion_blur \
  --strength len9_angle45
```

## Step 3: Run model inference

Run your selected backbone or GeoLaSt-enhanced model on normal and diagnostic
pairs. Save changed-class probability maps as `.npy` or grayscale `.png` files.
The evaluation tool is model-agnostic and only requires probability maps.

Expected output:

```text
outputs/probs/normal/*.npy
outputs/probs/reverse_t2_motion/*.npy
```

## Step 4: Evaluate diagnostic metrics

```bash
python tools/evaluate_prediction_dir.py \
  --prob-dir outputs/probs/reverse_t2_motion \
  --normal-prob-dir outputs/probs/normal \
  --label-dir DATA/LEVIR-CD/test/label \
  --task real_change \
  --threshold 0.5 \
  --ignore-radius 3 \
  --output-csv outputs/metrics/reverse_t2_motion.csv
```

## Paper table output mapping

| Table | Purpose | Expected generated CSV |
| --- | --- | --- |
| 2 | Main LEVIR-CD diagnostic comparison | `results/table2_main_levir_diagnostic.csv` |
| 3 | Threshold fairness checks | `results/table3_threshold_fairness.csv` |
| 4 | Component ablation | `results/table4_ablation.csv` |
| 5 | LEVIR-CD baseline comparison | `results/table5_bcd_baselines_levir.csv` |
| 6 | Cross-dataset BCD validation | `results/table6_cross_dataset_bcd.csv` |
| 7 | Stronger-backbone extension | `results/table7_stronger_backbone.csv` |
| 8 | SCD/BDA extension | `results/table8_scd_bda_extension.csv` |

## Paper figures

The main figure-generation scripts should read CSV files from `results/` and
write image outputs to `figures/outputs/`.

Example:

```bash
python tools/plot_paper_tables.py \
  --csv results/table2_main_levir_diagnostic.csv \
  --x model \
  --y normal_f1 reverse_ncr_auc real_degraded_f1 delta_fp_out \
  --output figures/outputs/table2_summary.png
```

Figures based on qualitative case mining require saved RGB images, labels, and
prediction maps. These assets are not included in the repository.

## Current release status

This release contains the reusable diagnostic and reliability modules, method
schematics, configuration templates, and scripts. To fully reproduce the
manuscript, users must provide:

- dataset roots,
- model checkpoints,
- third-party backbone repositories,
- exact probability maps or scripts for model inference.
