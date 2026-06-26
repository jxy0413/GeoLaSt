# SpaceNet7-RQM Benchmark Definition

SpaceNet7-RQM is a derived natural observation-mismatch benchmark for testing
whether change models remain reliable under original monthly satellite
observations. It complements controlled synthetic degradation diagnostics by
using real temporal image pairs from the public SpaceNet 7 building dataset.

## Purpose

The benchmark is designed to evaluate reliability behavior, not to replace
standard clean-pair BCD datasets. It focuses on:

- stable pairs with no annotated building-footprint change;
- change pairs derived from building-footprint additions or removals;
- high- and low-quality-mismatch subsets stratified by model-independent QMS;
- stable-pair TA-NCR, high-QM change F1, recall, and outside-GT false positives.

## Raw data policy

Raw SpaceNet 7 imagery is not redistributed in this repository. Users should
download it from the official SpaceNet public dataset and follow the original
license and attribution requirements. GeoLaSt releases the derived benchmark
definition, construction/evaluation scripts, metadata schema, and reproduction
notes needed to reproduce the split.

## Metadata schema

The benchmark metadata schema includes:

- AOI-level train/validation/test split definitions;
- pair manifests containing AOI, month indices, pair type, and patch IDs;
- patch manifests containing crop coordinates, label paths, ignore-mask paths,
  QMS values, and high-/low-QM subset assignments;
- derived building-change labels and ignore-mask metadata;
- construction and evaluation command templates.

Large generated arrays, raw RGB tiles, checkpoints, and prediction dumps are not
tracked in git. Small versioned manifests or metadata files can be distributed
as GitHub/Zenodo release assets when the public archive is finalized.

## Benchmark construction

The benchmark is derived after splitting AOIs, preventing the same AOI from
appearing in train, validation, and test. Building-change labels are generated
from footprint differences. Stable pairs denote no annotated building-footprint
change, not complete physical scene invariance. Ignore masks are used around
ambiguous footprint differences and invalid pixels.

For change pairs, QMS is computed outside a dilated annotated change region so
that true building changes do not dominate the quality-mismatch score. For
stable pairs, QMS is computed on valid pixels after excluding ignore regions.

## QMS interpretation

QMS is a model-independent stratification score based on local sharpness,
gradient, contrast, high-frequency, and radiometric cues. It is used only to
assign high-/low-QM subsets.

QMS is not:

- a supervision target;
- a loss term;
- an evaluation label;
- a threshold-selection criterion;
- an input to the prediction model during evaluation.

Because GeoLaSt also uses low-level quality cues, the paper reports sanity
checks to reduce circular-logic concerns: QMS is fitted before model inference,
all models are evaluated on the same subsets, QMS is not a proxy for annotated
change size, and baseline reliability errors increase with QMS more strongly
than GeoLaSt errors.

## Recommended reporting

When reporting SpaceNet7-RQM results, state explicitly that:

- evaluation uses original monthly observations without synthetic degradation;
- raw SpaceNet 7 imagery is not redistributed;
- stable pairs mean no annotated building-footprint change;
- low absolute F1 values may reflect unannotated vegetation, water, shadow,
  vehicle, seasonal, and construction dynamics;
- the benchmark is a natural stress validation of relative reliability behavior.

## Suggested directory layout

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
  figures/
    candidates/
```

The exact local paths are user-defined and should be configured outside the git
repository.
