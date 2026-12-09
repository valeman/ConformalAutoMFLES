"""Minimal zero-dependency base primitives for standalone ConformalAuto* packages."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
import numpy as np


@dataclass
class ForecastResult:
    """Multi-step point + distribution-free conformal interval forecast."""

    predictions: np.ndarray
    intervals: np.ndarray
    alphas: tuple[float, ...]

    @property
    def mean(self) -> np.ndarray:
        return self.predictions

    @property
    def lower(self) -> np.ndarray:
        return self.intervals[:, 0]

    @property
    def upper(self) -> np.ndarray:
        return self.intervals[:, 1]


@dataclass
class UnivariateResult:
    """Streaming one-step conformal forecast output."""

    intervals: np.ndarray
    predictions: np.ndarray
    alphas: tuple[float, ...]
    y: np.ndarray

    @property
    def coverage(self):
        iv = self.intervals if self.intervals.ndim == 3 else self.intervals[:, :, None]
        inside = (iv[:, 0, :] <= self.y[:, None]) & (self.y[:, None] <= iv[:, 1, :])
        c = inside.mean(axis=0)
        return float(c[0]) if self.intervals.ndim == 2 else c


def _series(y, name: str = "y") -> np.ndarray:
    a = np.asarray(y, dtype=np.float64).ravel()
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a non-empty series of finite numbers.")
    return a


def _levels(alpha, default: float) -> tuple[tuple[float, ...], bool]:
    if alpha is None:
        alpha = default
    single = np.ndim(alpha) == 0
    al = (float(alpha),) if single else tuple(float(a) for a in alpha)
    for a in al:
        if not 0.0 < a < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1.")
    return al, single


class _Univariate:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def get_params(self, deep: bool = False):
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {k: getattr(self, k) for k in names}

    def _check(self):
        if not getattr(self, "_fitted", False):
            raise RuntimeError("Call fit() first.")
