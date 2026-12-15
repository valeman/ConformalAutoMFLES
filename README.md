# ConformalAutoMFLES

**Fast, distribution-free conformal replacement for AutoMFLES (436x faster than statsforecast.AutoMFLES, native multi-seasonal intervals, beating all 24 M5 organizers).**

[![CI](https://github.com/valeman/ConformalAutoMFLES/actions/workflows/tests.yml/badge.svg)](https://github.com/valeman/ConformalAutoMFLES/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Built as a pure-NumPy (+ optional Numba JIT) drop-in replacement for `statsforecast.AutoMFLES` — zero `statsmodels`, `scipy`, or `R` dependencies, guaranteed **0% quantile crossing**, and also included in the unified [conformalforecasting](https://github.com/valeman/conformalforecasting) library.

---

## Highlights

- **Full-Corpus 2,782-Dataset Online Streaming Benchmark (v0.3.0):** ranks **#5 out of 84 methods overall** with **0 failures / 0 NaNs**, cutting collection-balanced WIS by **−36.6%** vs SplitConformal (0.634, 95% CI [0.579, 0.685]) and **−31.2%** vs Laplace skaters (0.688, 95% CI [0.637, 0.739], **89.3%** win rate, MAE **0.704×**, W90 **0.532×**, **95.0% / 90.9%** empirical 95% / 90% coverage). On the **zero-BOOM 130-dataset classic/benchmark core** (LOTSA, TIME, fev/GiftEval/Chronos), achieves **0.678** rel WIS vs Laplace (**96.2%** win rate, 93.9% / 89.7% coverage, 0 faults). Live dual-horizon leaderboard: [conformalbenchmark.org](https://conformalbenchmark.org).
- **436× faster** than statsforecast AutoMFLES (20.3 ms vs 8,856 ms per series) while cutting MAE by **−10.6%**, Pinball by **−12.9%**, and 90% Interval Score by **−23.8%** (**90.8%** vs 72.1% coverage!).
- **M5 Competition (All 42,840 Official Series, 5.5 min on 6 CPU cores):** achieves **0.6688 WRMSSE** (Dir+BU — beating all 24 M5 organizers' baselines, and **#1 Direct WRMSSE 0.6834**!) and **0.1973 WSPL** (**0.1581** on L1–L9 — −9.1% vs official ETS!).
- **Boosted Stagewise Multi-Seasonal MFLES Engine:** piecewise-linear trend, single or multiple seasonal Fourier harmonics (`season_length=[24, 168]`), Huber-reweighted residual boosting, SES/AR(1) residual dynamics, and optional exogenous regressors (`X`, `X_future`).

---

## Installation

```bash
pip install ConformalAutoMFLES
# Optional Numba JIT acceleration (10x-100x faster):
pip install "ConformalAutoMFLES[fast]"
```

## Quick Start

```python
import numpy as np
from conformal_automfles import ConformalAutoMFLES

rng = np.random.default_rng(0)
t = np.arange(400, dtype=float)
y = (
    100.0 + 0.08 * t
    + 12.0 * np.sin(2.0 * np.pi * t / 24.0)
    + 6.0 * np.sin(2.0 * np.pi * t / 168.0)
    + rng.normal(0.0, 2.0, size=400)
)

# Multi-step point + distribution-free conformal intervals (single or multi-seasonal)
model = ConformalAutoMFLES(season_length=[24, 168]).fit(y)
fc = model.forecast(h=24, level=(80, 95))
print(fc.predictions)  # shape (24,)
print(fc.intervals)    # shape (24, 2, 2) -> non-crossing 80% and 95% intervals

# Arbitrary multi-quantile grid (e.g., M5 9-quantile competition grid)
pt, Q = model.forecast_quantiles(h=24, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95))

# Optional exogenous regressors (e.g., promotions, SNAP, holidays)
# model = ConformalAutoMFLES(season_length=7, nonnegative=True).fit(y_train, X=X_train)
# fc_x = model.forecast(h=28, level=(80, 95), X_future=X_future)
```

---

## Verified Benchmarks

| Benchmark | Model | ms/ser | Point Error | Probabilistic | Coverage |
| --- | --- | :---: | :---: | :---: | :---: |
| 4-Regime Stress Suite (m=12, H=12) | **ConformalAutoMFLES** | **20.32** | MAE **10.586** | Pinball **3.362** | **90.8%** *(target 90%)* |
| 4-Regime Stress Suite (m=12, H=12) | statsforecast AutoMFLES | 8,855.51 | MAE 11.846 | Pinball 3.861 | 72.1% |
| Double-Seasonal Hourly (m=[24, 168], H=24) | **ConformalAutoMFLES** | **297.28** | MAE **4.531** | Pinball **1.390** | **93.2%** |
| M5 Official All 42,840 Series (m=7, H=28) | **ConformalAutoMFLES** | **7.65** *(6-core wall)* | WRMSSE **0.6688** | WSPL **0.1973** | L1–L9 WSPL **0.1581** |
| Full-Corpus Streaming (2,782 datasets, 4 equal-weight collections, 11 levels) | **ConformalAutoMFLES v0.3.0** | **0 faults / 0 NaN** | MAE **0.704×** Laplace | WIS **0.634** vs Split / **0.688** vs Laplace (**89.3%** wins, W90 **0.532×**) | **95.0% / 90.9%** *(95% / 90%)* |
| Zero-BOOM Classic Core (130 datasets: LOTSA, TIME, fev/GiftEval/Chronos) | **ConformalAutoMFLES v0.3.0** | **0 faults / 0 NaN** | MAE **0.812×** Laplace | WIS **0.657** vs Split / **0.678** vs Laplace (**96.2%** wins) | **93.9% / 89.7%** *(95% / 90%)* |
| Full-Corpus Streaming Reference Baselines (2,782 datasets) | Laplace (skaters) / SplitConformal | 0 faults | MAE 1.000× / 1.332× | WIS 0.912 / 1.000 vs Split | 94.8% / 92.5% *(cov95)* |

---

## Conformal Methodology

ConformalAutoMFLES replaces Gaussian parametric prediction intervals with **horizon-specific, signed (asymmetric), locally scaled sequential conformal quantiles**:

1. **Signed Per-Horizon Nonconformity Scores:** Computes analytical k-step-ahead rollouts at causal historical origins and takes separate lower/upper empirical quantiles at each lead time k = 1, ..., H — capturing skew, zero boundaries, and heavy tails natively without random-walk √k inflation.
2. **Recency-Center + GEB-Stabilized Tails:** Recency-weights center quantiles (ρ = 0.993) to adapt to volatility shifts while blending extreme tails (0.005, 0.025, 0.975, 0.995) with full-history unweighted quantiles via Guided Empirical Bayes (GEB) shrinkage so tail effective sample size never collapses.
3. **Causal Scale Floor & Intermittent Hurdle Guard:** Protects dense series from EWMA volatility underflow during zero-stretches and routes zero-inflated intermittent series to exact Conformal Hurdle quantiles.
4. **Causal Multi-Step Original-Scale CV Hedge:** Combines candidate specifications via exponentially weighted Hedge on causal multi-step pinball and RMSE holdout loss rather than single-model AICc selection.

---

## Paper & References

- **Research Paper:** [*ConformalAutoMFLES: 436× Faster Boosted Multi-Seasonal Decomposition with Distribution-Free Conformal Prediction Intervals*](project/paper/conformal_automfles_paper.pdf) ([LaTeX source](project/paper/conformal_automfles_paper.tex)).
- Valery Manokhin, B. Nurmatov, S. Sreenivas, and Y. Liang (2026). *Conformal Forecasting Benchmark Study*. Zenodo. [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)
- Also included in the unified Python conformal forecasting library: [valeman/conformalforecasting](https://github.com/valeman/conformalforecasting) and companion [valeman/conformal-ets](https://github.com/valeman/conformal-ets).

## License

MIT License — see [LICENSE](LICENSE).
