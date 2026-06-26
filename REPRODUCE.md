# Reproducing Paper Results

This document maps paper tables and figures to scripts, inputs, and expected
outputs. Final manuscript CSV files are not tracked because they can become
stale as checkpoints are updated. Regenerate tables locally from checkpoints,
saved probability maps, and the SpaceNet7-RQM construction scripts or versioned
benchmark manifests when provided as release assets.

## Step 1: Smoke tests

```bash
python tools/smoke_test.py --no-torch
python tools/smoke_test.py
```

The first command checks the protocol and metrics without requiring PyTorch.
The second command also checks the torch-based quality and gate modules.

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

Run the selected backbone or GeoLaSt-enhanced model on normal and diagnostic
pairs. Save changed-class probability maps as `.npy` or grayscale `.png` files.
The evaluation tools are model-agnostic and only require probability maps.

Expected layout:

```text
outputs/probs/normal/*.npy
outputs/probs/reverse_t2_motion/*.npy
outputs/probs/real_change_degraded/*.npy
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

Report validation-selected and matched-recall thresholds separately when
reproducing threshold-fairness tables.

## Paper table output mapping

| Table | Purpose | Expected generated CSV |
| --- | --- | --- |
| 2 | GeoLaSt-B implementation details | manuscript table assembled from configuration values |
| 3 | Main LEVIR-CD diagnostic comparison | `results/table3_main_levir_diagnostic.csv` |
| 4 | Threshold fairness checks | `results/table4_threshold_fairness.csv` |
| 5 | Component ablation | `results/table5_ablation.csv` |
| 6 | SpaceNet7-RQM natural mismatch validation | `results/table6_spacenet7_rqm.csv` |
| 7 | LEVIR-CD contextual BCD baseline comparison | `results/table7_bcd_baselines_levir.csv` |
| 8 | Cross-dataset BCD validation | `results/table8_cross_dataset_bcd.csv` |
| 9 | Stronger-backbone extension | `results/table9_stronger_backbone.csv` |
| 10 | SCD/BDA extension | `results/table10_scd_bda_extension.csv` |

## SpaceNet7-RQM reproduction

SpaceNet7-RQM is evaluated on original monthly observations; no synthetic
degradation is applied during evaluation. Reconstruct it from the official
SpaceNet 7 imagery using `tools/prepare_spacenet7_rqm.py`, or from versioned
manifests when they are provided as release assets. The expected generated
artifacts are:

```text
spacenet7_rqm/
  manifests/
    aoi_split.csv
    pairs.csv
    patches.csv
    qms_metadata.csv
  derived/
    labels/
    ignore_masks/
  results/
    table6_spacenet7_rqm.csv
```

QMS metadata is used only to assign high-/low-QM subsets. It is not used as a
training label, loss term, prediction label, or threshold-selection target.

## Paper figures

The main figure-generation scripts should read CSV files from `results/` and
write outputs to `figures/outputs/`.

| Figure | Purpose | Typical inputs |
| --- | --- | --- |
| 1 | Motivation example | RGB images, GT, BIT/GeoLaSt predictions, quality cue overlay |
| 2 | Diagnostic protocol and observations | diagnostic protocol metadata, NCR summaries, threshold curves |
| 3 | GeoLaSt framework | static schematic asset |
| 4 | LEVIR-CD diagnostic result summary | Table 3/4 CSVs and selected visual case |
| 5 | SpaceNet7-RQM qualitative validation | SpaceNet7-RQM RGB images, labels, BIT/GeoLaSt predictions |
| 6 | Cross-dataset qualitative comparison | RGB images, labels, BIT/GeoLaSt predictions |

Qualitative figures require saved RGB images, labels, and prediction maps. These
large assets are not tracked in git.

## Current release status

The repository contains reusable diagnostic and reliability modules, method
schematics, configuration templates, and scripts. To fully reproduce manuscript
numbers, users must provide:

- dataset roots;
- model checkpoints or retraining scripts;
- third-party backbone repositories where applicable;
- saved probability maps or scripts for model inference;
- SpaceNet7 raw imagery from the official SpaceNet public dataset.
