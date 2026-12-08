"""
State-of-the-Art (SOTA) Benchmark Submodules.

Each comparative baseline is isolated in its own submodule directory:
- hat/  : Hoeffding Adaptive Tree (wrapper over official `river` library)
- arf/  : Adaptive Random Forest (wrapper over official `river` library)
- bels/ : Broad Ensemble Learning System (verbatim `sepehrbakhshi/BELS`, Bakhshi et al., 2023)
- dacd/ : Dynamic Adaptive Concept Drift (Qi et al., Applied Intelligence, 2026)

`DACDModel` is loaded lazily so non-PyTorch models (e.g., BELS, HAT, ARF) avoid
importing PyTorch's OpenMP/MKL runtime when not needed.
"""

from .hat import HATModel
from .arf import ARFModel
from .bels import BELSModel


def __getattr__(name: str):
    if name == "DACDModel":
        from .dacd import DACDModel
        return DACDModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "HATModel",
    "ARFModel",
    "BELSModel",
    "DACDModel",
]
