# Installation

## Recommended environment

- Python 3.9 or 3.10
- PyTorch 2.0 or newer
- CUDA 11.8 or newer for GPU evaluation
- OpenCV, Pillow, NumPy, pandas, Matplotlib, PyYAML

## Install from source

```bash
git clone https://github.com/jxy0413/GeoLaSt.git
cd GeoLaSt
conda create -n geolast python=3.10 -y
conda activate geolast
pip install -r requirements.txt
pip install -e .
python tools/smoke_test.py
```

## Optional third-party backbones

The reusable GeoLaSt modules do not require a specific change detection
backbone. To reproduce the exact paper experiments, install the corresponding
upstream repositories for BIT, LWGANet, SCanNet, and the BDA backbone, then point
the configuration files to those local repositories.

Recommended practice:

```text
external/
  BIT/
  LWGANet/
  SCanNet/
  DisasterAdaptiveNet/
```

Do not commit third-party repositories, datasets, or checkpoints into this
repository.
