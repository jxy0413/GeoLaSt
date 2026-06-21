# Dataset Preparation

This repository expects datasets to be prepared outside the repository root.
Set paths in `configs/datasets/*.yaml` or pass them as command-line arguments.

## Binary change detection

Expected generic layout:

```text
DATA_ROOT/
  train/
    A/
    B/
    label/
  val/
    A/
    B/
    label/
  test/
    A/
    B/
    label/
```

The same layout can be used for LEVIR-CD, WHU-CD, SYSU-CD, S2Looking, and CDD
after dataset-specific preprocessing.

## Semantic change detection

For SECOND/ST-style SCD experiments:

```text
SECOND_ST_ROOT/
  train/
    im1/
    im2/
    label1/
    label2/
  val/
    im1/
    im2/
    label1/
    label2/
  test/
    im1/
    im2/
    label1/
    label2/
```

Some processed versions use `label1_gray` and `label2_gray`; the SCD evaluation
scripts should support both names.

## Building damage assessment

For xBD-style BDA experiments, keep the original pre/post-disaster images and
damage labels in the format required by the selected BDA backbone. GeoLaSt-D
diagnostics derive binary damaged-region responses from damage labels for
reporting NCR and outside-GT false positives.

## Do not commit data

Datasets are usually subject to separate licenses and can be very large. Keep
them outside the Git repository and document download links in `MODEL_ZOO.md` or
project releases.
