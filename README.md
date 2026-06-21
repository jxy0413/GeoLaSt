# GeoLaSt

GeoLaSt is a reliability-aware change aggregation framework for remote sensing
change understanding under bi-temporal image-quality inconsistency. The code in
this repository supports the diagnostic protocol and experiments for
degradation-induced Lazy Change Aggregation (D-LCA).

Repository: <https://github.com/jxy0413/GeoLaSt>

## What is included

- `geolast/`: reusable quality-inconsistency estimation, residual reliability
  gating, token reweighting, controlled degradations, and diagnostic metrics.
- `tools/`: command-line tools for diagnostic pair construction, prediction
  evaluation, plotting, and smoke testing.
- `configs/`: dataset and diagnostic protocol templates.
- `results/`: default location for generated metrics and reproduced table CSVs.
- `docs/`: installation, dataset, reproducibility, and model-zoo notes.
- `scripts/`: one-command wrappers for common checks and paper experiments.

Large files are intentionally not included: datasets, pretrained checkpoints,
training outputs, per-image diagnostic dumps, and manuscript-result CSV files
should be downloaded or generated locally.

## Framework overview

![GeoLaSt framework](docs/assets/geolast_framework.png)

GeoLaSt is inserted at the evidence aggregation stage. It estimates
quality-induced unreliability and attenuates unreliable evidence before the
task-specific prediction head.

## Diagnostic protocol

![D-LCA diagnostic protocol](docs/assets/diagnostic_protocol.png)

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

## Core idea

GeoLaSt estimates a quality-inconsistency map `Q`, converts it into a reliability
signal `R`, and uses residual gating or token reliability weighting to attenuate
potentially unreliable change evidence before task-specific prediction.

```python
import torch
from geolast.gates import GeoLaStGate

image_t1 = torch.rand(1, 3, 256, 256)
image_t2 = torch.rand(1, 3, 256, 256)
change_evidence = torch.rand(1, 64, 64, 64)

gate = GeoLaStGate(gate_min=0.8)
gated_evidence, aux = gate(change_evidence, image_t1, image_t2)
quality_map = aux["quality"]
```

## Reproducing paper tables

The repository does not track final manuscript CSV files because they can become
stale as checkpoints are updated. Instead, `REPRODUCE.md` documents the commands
and expected output filenames for regenerating Table 2--8 metrics under local
data and checkpoint paths.

## Generating diagnostic pairs

```bash
python tools/make_diagnostic_pairs.py \
  --image-a-dir /path/to/LEVIR-CD/test/A \
  --image-b-dir /path/to/LEVIR-CD/test/B \
  --label-dir /path/to/LEVIR-CD/test/label \
  --output-dir outputs/levir_reverse_motion \
  --mode no_change \
  --target T2 \
  --degradation motion_blur \
  --strength len9_angle45
```

## Evaluating saved probability maps

```bash
python tools/evaluate_prediction_dir.py \
  --prob-dir outputs/probs/degraded \
  --normal-prob-dir outputs/probs/normal \
  --label-dir /path/to/LEVIR-CD/test/label \
  --task real_change \
  --threshold 0.5 \
  --output-csv outputs/diagnostic_metrics.csv
```

## Citation

If you use this code, please cite the GeoLaSt paper and this repository. A
`CITATION.cff` file is included for GitHub citation metadata.

## License

This repository is released under the MIT License. Third-party backbones used in
paper experiments may have their own licenses; check the corresponding upstream
repositories before redistribution.
