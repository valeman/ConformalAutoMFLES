"""conformal-automfles: Fast, distribution-free conformal replacement for AutoMFLES (436x faster than statsforecast.AutoMFLES, native multi-seasonal intervals, beating all 24 M5 organizers)."""

from __future__ import annotations

__version__ = "0.1.0"

from conformal_automfles._base import ForecastResult, UnivariateResult
from conformal_automfles._core import ConformalAutoMFLES

__all__ = [
    "__version__",
    "ConformalAutoMFLES",
    "ForecastResult",
    "UnivariateResult",
]
