"""GeoLaSt core utilities.

Imports are lazy so metric and degradation tools can run in lightweight
environments without importing PyTorch. Accessing gate or quality modules still
requires PyTorch.
"""

__all__ = [
    "GeoLaStGate",
    "QualityCueEstimator",
    "apply_feature_gate",
    "binary_metrics",
    "delta_fp_out",
    "fp_outside_gt",
    "ncr_auc",
    "residual_gate",
    "token_reweight",
]


def __getattr__(name):
    if name in {"GeoLaStGate", "apply_feature_gate", "residual_gate", "token_reweight"}:
        from . import gates

        return getattr(gates, name)
    if name == "QualityCueEstimator":
        from .quality import QualityCueEstimator

        return QualityCueEstimator
    if name in {"binary_metrics", "delta_fp_out", "fp_outside_gt", "ncr_auc"}:
        from . import metrics

        return getattr(metrics, name)
    raise AttributeError(name)
