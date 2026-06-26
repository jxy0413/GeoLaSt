# GeoLaSt

GeoLaSt is a reliability-aware change aggregation framework for remote sensing
change understanding under bi-temporal image-quality mismatch. It is designed
to diagnose and reduce quality-induced pseudo-change responses while keeping
normal change detection performance close to the underlying backbone.

Repository: <https://github.com/jxy0413/GeoLaSt>

## What is released

- Reusable GeoLaSt modules for quality-inconsistency estimation, residual
  reliability gating, token reliability weighting, diagnostic degradations, and
  pseudo-change metrics.
- Command-line tools for constructing diagnostic pairs, evaluating saved
  probability maps, plotting paper-style summaries, and running smoke tests.
- Configuration templates for common BCD, SCD, and BDA datasets.
- SpaceNet7-RQM benchmark construction and evaluation tools, including
  AOI-level split logic, pair/patch manifest schemas, quality-mismatch score
  (QMS) metadata definitions, ignore-mask definitions, and reproduction notes.
- Figure assets and documentation needed to understand the released pipeline.

## What is not included

Large or license-sensitive files are intentionally not tracked:

- raw SpaceNet 7 imagery or other public benchmark imagery;
- pretrained checkpoints and third-party backbone weights;
- per-image prediction dumps or probability maps;
- final manuscript result CSV files that may become stale as checkpoints change;
- generated training outputs, logs, and local cache files.

Raw SpaceNet 7 imagery should be downloaded from the official SpaceNet public
dataset. This repository releases the benchmark definition and scripts needed
to reproduce SpaceNet7-RQM from the official source. Versioned manifests and
small metadata files can be attached as GitHub/Zenodo release assets when the
public archive is finalized.

## Framework overview

![GeoLaSt framework](docs/assets/geolast_framework.png)

GeoLaSt is inserted at the evidence aggregation stage. It estimates
quality-induced unreliability and attenuates unreliable evidence before the
task-specific prediction head. For token-based models, token reliability weights
can additionally reweight semantic evidence aggregation.

## Diagnostic protocol

![GeoLaSt diagnostic protocol](docs/assets/diagnostic_protocol.png)

The diagnostic protocol separates normal-pair accuracy from nuisance change
responses using same-image controls, no-change degraded pairs, real-change
degraded pairs, temporal-order tests, threshold-averaged NCR (TA-NCR), and
outside-ground-truth false positives.

## Quick start

```bash
conda create -n geolast python=3.10 -y
conda activate geolast
pip install -r requirements.txt
pip install -e .
python tools/smoke_test.py
```

Expected output:

```text
GeoLaSt smoke test passed.
```

If PyTorch is not installed yet, run a lightweight protocol check first:

```bash
python tools/smoke_test.py --no-torch
```

## Minimal usage

```python
import torch
from geolast.gates import GeoLaStGate

image_t1 = torch.rand(1, 3, 256, 256)
image_t2 = torch.rand(1, 3, 256, 256)
change_evidence = torch.rand(1, 64, 64, 64)

gate = GeoLaStGate(gate_min=0.8)
gated_evidence, aux = gate(change_evidence, image_t1, image_t2)
quality_map = aux["quality"]
reliability_map = aux["reliability"]
```

## Reproducing paper results

Start from `REPRODUCE.md`, which maps each paper table and figure to expected
inputs and generated files. The evaluation scripts are model-agnostic: they
operate on saved changed-class probability maps, so users can evaluate BIT,
LWGANet, GeoLaSt-enhanced models, or their own backbones with the same metric
implementation.

For dataset preparation and SpaceNet7-RQM details, see:

- `DATASETS.md`
- `docs/SPACE_NET7_RQM.md`

## Citation

If you use GeoLaSt or SpaceNet7-RQM, please cite the paper and this repository.
Citation metadata is provided in `CITATION.cff`. A Zenodo DOI can be added after
the public v1.0 release is archived.

## License

This repository is released under the MIT License. Third-party backbones and
public datasets used in the paper may have their own licenses; check the
corresponding upstream repositories and dataset providers before redistribution.
