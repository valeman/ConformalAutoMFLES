"""Minimal zero-dependency base primitives for ConformalAutoMFLES."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np

__all__ = ["ForecastResult", "UnivariateResult", "_series", "_levels", "_Univariate"]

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
    """Streaming one-step conformal forecast output.

    ``intervals`` has shape ``(T, 2)`` for a single miscoverage level or
    ``(T, 2, A)`` for a sequence of levels; ``predictions`` has shape ``(T,)``.
    """

    intervals: np.ndarray
    predictions: np.ndarray
    alphas: tuple[float, ...]
    y: np.ndarray

    @property
    def coverage(self):
        """Empirical share of realized outcomes inside each interval."""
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
    """Shared univariate forecasting driver with sklearn-style parameter API."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha

    def get_params(self, deep: bool = False) -> dict:
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {k: getattr(self, k) for k in names}

    def _check(self) -> None:
        if not getattr(self, "_fitted", False):
            raise RuntimeError("Call fit() first.")

    def predict_interval(self, alpha=None):
        """Interval for the next value: shape ``(2,)`` or ``(2, A)``."""
        self._check()
        al, single = _levels(alpha, self.alpha)
        lo, hi, _ = self._forecast(np.empty(0), al, 1)
        out = np.stack([lo[:, 0], hi[:, 0]])
        return out[:, 0] if single else out

    def predict(self) -> float:
        """Point forecast of the next value."""
        self._check()
        return float(self._forecast(np.empty(0), (0.5,), 1)[2][0])

    def update(self, values):
        """Learn newly observed values (one batch)."""
        self._check()
        self._learn(_series(values, "values"))
        return self

    def run(self, y, alpha=None, batch_size: int = 1) -> UnivariateResult:
        """Replay ``y`` strictly causally with ``batch_size`` steps per update."""
        self._check()
        y = _series(y)
        b = int(batch_size)
        if b < 1:
            raise ValueError("batch_size must be a positive integer.")
        al, single = _levels(alpha, self.alpha)
        T = y.size
        iv = np.empty((T, 2, len(al)))
        pt = np.empty(T)
        for s in range(0, T, b):
            e = min(s + b, T)
            lo, hi, p = self._forecast(y[s:e], al, e - s)
            iv[s:e, 0, :], iv[s:e, 1, :], pt[s:e] = lo.T, hi.T, p
            self._learn(y[s:e])
        return UnivariateResult(iv[:, :, 0] if single else iv, pt, al, y)
