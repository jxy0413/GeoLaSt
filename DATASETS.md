# Dataset Preparation

Datasets are expected to live outside the repository root. Set paths in
`configs/datasets/*.yaml` or pass them as command-line arguments. Do not commit
raw imagery, checkpoints, prediction maps, or generated training outputs.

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
after dataset-specific preprocessing. Cross-dataset diagnostics use the same
metric definitions and controlled degradation settings whenever predictions are
available.

## SpaceNet7-RQM

SpaceNet7-RQM is a derived natural observation-mismatch benchmark built from
official SpaceNet 7 monthly imagery. This repository does not redistribute raw
SpaceNet 7 images. Users should obtain the imagery from the official SpaceNet
public dataset and follow the original license and attribution requirements.

The released repository provides the tools and documentation needed to construct
the SpaceNet7-RQM benchmark. The versioned benchmark definition is intended to
include:

- AOI-level train/validation/test split definitions;
- pair and patch manifests with AOI, month, pair type, and patch identifiers;
- derived building-change labels and ignore-mask metadata;
- model-independent QMS values and high-/low-QM subset assignments;
- scripts or command templates for benchmark construction and evaluation.

Recommended raw-data location:

```text
SPACENET7_ROOT/
  train/
    <AOI folders and monthly imagery from the official SpaceNet 7 release>
  csvs/
    sn7_train_ground_truth_pix.csv
```

The benchmark split should be reconstructed from the deterministic split logic
or from versioned manifests when they are provided as release assets, rather
than by randomly sampling AOIs again. QMS is used only for subset
stratification; it is not a supervision target, loss term, prediction label, or
threshold.

See `docs/SPACE_NET7_RQM.md` for the exact benchmark interpretation and
reproducibility notes.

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

Some processed versions use `label1_gray` and `label2_gray`; SCD evaluation
scripts should support both names.

## Building damage assessment

For xBD-style BDA experiments, keep the original pre/post-disaster images and
damage labels in the format required by the selected BDA backbone. GeoLaSt-D
diagnostics derive binary damaged-region responses from damage labels for
reporting NCR and outside-GT false positives.

## Storage policy

Large files should remain outside git. If a release asset is needed, package
only derived manifests, metadata, and small examples. Use GitHub Releases or a
future Zenodo archive for versioned metadata; use regional cloud storage only
as an optional mirror, not as the primary archival source.
