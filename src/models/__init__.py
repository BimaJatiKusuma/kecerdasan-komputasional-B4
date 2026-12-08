"""
Decoupled Dynamic Adaptive Benchmark - Model Registry
Provides unified factory for all 10 streaming models.
"""

from typing import Any, Dict, List, Optional
from .base import StreamModelBase, OnlineScaler
from .baselines import DecisionTreeBaseline, OnlineSVMBaseline, OnlineANNBaseline
from .hybrids import DT_ASP_Model, SVM_ASP_Model, ANN_ASP_Model
from .sota import HATModel, ARFModel, BELSModel


def _get_dacd_cls():
    from .sota.dacd import DACDModel
    return DACDModel


MODEL_REGISTRY = {
    # 3 Pure Baselines
    "DT": DecisionTreeBaseline,
    "SVM": OnlineSVMBaseline,
    "ANN": OnlineANNBaseline,
    # 3 Proposed Decoupled Hybrids
    "DT+ASP": DT_ASP_Model,
    "SVM+ASP": SVM_ASP_Model,
    "ANN+ASP": ANN_ASP_Model,
    # 4 SOTA Baselines
    "HAT": HATModel,
    "ARF": ARFModel,
    "BELS": BELSModel,
    "DACD": None,  # Resolved lazily via _get_dacd_cls()
}

ALL_MODEL_NAMES = [
    "DT",
    "DT+ASP",
    "SVM",
    "SVM+ASP",
    "ANN",
    "ANN+ASP",
    "HAT",
    "ARF",
    "BELS",
    "DACD",
]


def build_model(
    model_name: str,
    seed: int = 42,
    num_classes: int = 2,
    classes: Optional[List[Any]] = None,
    **kwargs,
) -> StreamModelBase:
    """Instantiates any benchmark model by name with uniform interface."""
    name_upper = model_name.strip()
    if name_upper not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODEL_REGISTRY.keys())}")

    cls = _get_dacd_cls() if name_upper == "DACD" else MODEL_REGISTRY[name_upper]

    if name_upper in ("SVM", "ANN"):
        return cls(seed=seed, classes=classes, **kwargs)
    elif name_upper in ("DT+ASP", "SVM+ASP", "ANN+ASP"):
        return cls(seed=seed, num_classes=num_classes, classes=classes, **kwargs)
    elif name_upper == "BELS":
        return cls(seed=seed, classes=classes, **kwargs)
    elif name_upper == "DACD":
        return cls(seed=seed, classes=classes, **kwargs)
    else:
        return cls(seed=seed, **kwargs)


def __getattr__(name: str):
    if name == "DACDModel":
        return _get_dacd_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StreamModelBase",
    "OnlineScaler",
    "DecisionTreeBaseline",
    "OnlineSVMBaseline",
    "OnlineANNBaseline",
    "DT_ASP_Model",
    "SVM_ASP_Model",
    "ANN_ASP_Model",
    "HATModel",
    "ARFModel",
    "BELSModel",
    "DACDModel",
    "MODEL_REGISTRY",
    "ALL_MODEL_NAMES",
    "build_model",
]
