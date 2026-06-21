# Backbone Adapters

GeoLaSt is intended to be inserted at the evidence aggregation stage. The core
package is backbone-agnostic, while optional adapters show how to connect it to
specific tasks.

## GeoLaSt-S with SCanNet

`geolast.adapters.scannet.build_geolast_scannet()` builds a SCanNet-based
GeoLaSt-S model if the upstream SCanNet repository is available on `PYTHONPATH`.
The adapter gates the change-evidence branch while keeping the semantic
prediction branches unchanged.

## GeoLaSt-D with DisasterAdaptiveNet-style BDA

`geolast.adapters.disasteradaptivenet.GeoLaStDisasterAdaptiveNet` wraps a
DisasterAdaptiveNet-style backbone and applies a residual reliability gate before
the final damage prediction layer.

## Custom BCD backbones

For a binary change detector, insert GeoLaSt after the model constructs an
intermediate change-evidence representation:

```python
from geolast.gates import GeoLaStGate

gate = GeoLaStGate(gate_min=0.8)
change_evidence = backbone_interaction(features_t1, features_t2)
change_evidence, aux = gate(change_evidence, image_t1, image_t2)
prediction = prediction_head(change_evidence)
```

For token-based models, use `geolast.gates.token_reweight()` to reweight token or
attention aggregation weights with residual reliability.
