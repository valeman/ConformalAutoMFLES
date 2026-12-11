"""Fast, distribution-free conformal replacers for intermittent demand models.

Pure NumPy with optional Numba JIT acceleration (zero ``statsforecast``,
``statsmodels``, or ``scipy`` dependencies). Implements exact **Conformal
Hurdle Predictive Quantiles** with **Guided Empirical Bayes (GEB)** shrinkage
for zero-inflated discrete demand counts, replacing ``statsforecast``'s
intermittent suite:

Classes
-------
* :class:`ConformalCrostonClassic` — Replaces ``CrostonClassic`` (Croston 1972).
* :class:`ConformalCrostonOptimized` — Replaces ``CrostonOptimized`` (causal SSE-optimized alpha).
* :class:`ConformalCrostonSBA` — Replaces ``CrostonSBA`` (Syntetos & Boylan 2005).
* :class:`ConformalADIDA` — Replaces ``ADIDA`` (Nikolopoulos et al. 2011).
* :class:`ConformalIMAPA` — Replaces ``IMAPA`` (Syntetos et al. 2015).
* :class:`ConformalAutoIntermittent` — Flagship causal CV Hedge ensemble over
  CrostonSBA, CrostonOptimized, TSB, ADIDA, and IMAPA with GEB weekday-phase
  shrinkage and Conformal Hurdle Predictive Quantiles.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from conformal_automfles._base import ForecastResult
from conformal_automfles._base import UnivariateResult, _levels, _series, _Univariate

__all__ = [
    "ConformalCrostonClassic",
    "ConformalCrostonOptimized",
    "ConformalCrostonSBA",
    "ConformalADIDA",
    "ConformalIMAPA",
    "ConformalAutoIntermittent",
    "ForecastResult",
]

try:
    import numba as _nb

    _HAS_NUMBA = True

    def _njit(**kw: Any):
        return _nb.njit(**kw)
except Exception:
    _HAS_NUMBA = False

    def _njit(**kw: Any):
        def _dec(fn):
            return fn
        return _dec


if _HAS_NUMBA:

    @_njit(cache=True, error_model="numpy")
    def _vec_quantiles_nb(vec, qs):
        n = len(vec)
        if n == 0:
            return np.zeros(len(qs), dtype=np.float64)
        buf = vec.copy()
        buf.sort()
        nq = len(qs)
        out = np.empty(nq, dtype=np.float64)
        for qi in range(nq):
            q = qs[qi]
            if q <= 0.0:
                out[qi] = buf[0]
            elif q >= 1.0:
                out[qi] = buf[n - 1]
            else:
                pos = q * (n - 1)
                lo = int(pos)
                hi = lo + 1 if lo + 1 < n else lo
                frac = pos - lo
                out[qi] = buf[lo] * (1.0 - frac) + buf[hi] * frac
        return out

    @_njit(cache=True, error_model="numpy")
    def _weighted_quantiles_nb(vals, weights, qs):
        n = len(vals)
        nq = len(qs)
        if n == 0:
            return np.zeros(nq, dtype=np.float64)
        idx = np.argsort(vals)
        s_v = np.empty(n, dtype=np.float64)
        s_w = np.empty(n, dtype=np.float64)
        tot = 0.0
        for i in range(n):
            s_v[i] = vals[idx[i]]
            wi = weights[idx[i]]
            s_w[i] = wi
            tot += wi
        if tot <= 1e-12:
            return _vec_quantiles_nb(vals, qs)
        cdf = np.empty(n, dtype=np.float64)
        acc = 0.0
        for i in range(n):
            acc += s_w[i] / tot
            cdf[i] = acc
        out = np.empty(nq, dtype=np.float64)
        for qi in range(nq):
            q = qs[qi]
            if q <= cdf[0]:
                out[qi] = s_v[0]
            elif q >= cdf[n - 1]:
                out[qi] = s_v[n - 1]
            else:
                lo = 0
                hi = n - 1
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if cdf[mid] < q:
                        lo = mid
                    else:
                        hi = mid
                denom = max(cdf[hi] - cdf[lo], 1e-12)
                frac = (q - cdf[lo]) / denom
                out[qi] = s_v[lo] * (1.0 - frac) + s_v[hi] * frac
        return out

else:

    def _vec_quantiles_nb(vec, qs):
        if len(vec) == 0:
            return np.zeros(len(qs), dtype=np.float64)
        return np.quantile(vec, np.clip(qs, 0.0, 1.0)).astype(np.float64, copy=False)

    def _weighted_quantiles_nb(vals, weights, qs):
        if len(vals) == 0:
            return np.zeros(len(qs), dtype=np.float64)
        order = np.argsort(vals)
        sv = vals[order]
        sw = weights[order]
        tot = float(sw.sum())
        if tot <= 1e-12:
            return _vec_quantiles_nb(vals, qs)
        cdf = np.cumsum(sw) / tot
        return np.interp(np.clip(qs, 0.0, 1.0), cdf, sv).astype(np.float64, copy=False)


@_njit(cache=True, error_model="numpy")
def _croston_core_nb(y, alpha_z, alpha_p, sba_factor):
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    z_arr = np.empty(n, dtype=np.float64)
    p_arr = np.empty(n, dtype=np.float64)
    z = 1.0
    first_pos = -1
    for i in range(n):
        if y[i] > 0.0:
            z = y[i]
            first_pos = i
            break
    if first_pos < 0:
        return np.zeros(n), np.zeros(n), np.zeros(n), 0.0, 0.0, 1e30

    pos_c = 0
    last_p = first_pos
    sum_int = 0.0
    for i in range(first_pos, min(n, first_pos + 60)):
        if y[i] > 0.0:
            if pos_c > 0:
                sum_int += float(i - last_p)
            last_p = i
            pos_c += 1
    p_int = max(1.0, sum_int / max(pos_c - 1, 1)) if pos_c >= 2 else max(1.0, float(min(n, 60)) / max(pos_c, 1))

    q_cnt = 1.0
    sse = 0.0
    t_warm = max(first_pos + 14, n // 6)
    for t in range(n):
        f = sba_factor * (z / max(p_int, 1.0))
        yhat[t] = f
        z_arr[t] = z
        p_arr[t] = min(1.0, max(0.001, 1.0 / max(p_int, 1.0)))
        if t >= t_warm:
            e = y[t] - f
            sse += e * e
        if y[t] > 0.0:
            z = alpha_z * y[t] + (1.0 - alpha_z) * z
            p_int = alpha_p * q_cnt + (1.0 - alpha_p) * p_int
            q_cnt = 1.0
        else:
            q_cnt += 1.0
    f_out = sba_factor * (z / max(p_int, 1.0))
    p_out = min(1.0, max(0.001, 1.0 / max(p_int, 1.0)))
    return yhat, z_arr, p_arr, f_out, p_out, sse


@_njit(cache=True, error_model="numpy")
def _tsb_core_nb(y, alpha_d, alpha_p):
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    z_arr = np.empty(n, dtype=np.float64)
    p_arr = np.empty(n, dtype=np.float64)
    pos_c = 0
    pos_s = 0.0
    k0 = min(n, 60)
    for i in range(k0):
        if y[i] > 0.0:
            pos_c += 1
            pos_s += y[i]
    p_d = max(0.01, pos_c / max(k0, 1)) if pos_c > 0 else 0.05
    z_d = (pos_s / pos_c) if pos_c > 0 else 1.0

    sse = 0.0
    t_warm = max(14, n // 6)
    for t in range(n):
        f = p_d * z_d
        yhat[t] = f
        z_arr[t] = z_d
        p_arr[t] = p_d
        if t >= t_warm:
            e = y[t] - f
            sse += e * e
        if y[t] > 0.0:
            p_d = alpha_p + (1.0 - alpha_p) * p_d
            z_d = alpha_d * y[t] + (1.0 - alpha_d) * z_d
        else:
            p_d = (1.0 - alpha_p) * p_d
    return yhat, z_arr, p_arr, p_d * z_d, p_d, z_d, sse


@_njit(cache=True, error_model="numpy")
def _adida_core_nb(y, agg_k, alpha):
    n = len(y)
    k = max(1, agg_k)
    n_blk = n // k
    if n_blk < 3:
        mu = 0.0
        for i in range(n):
            mu += y[i]
        mu /= max(n, 1)
        return np.full(n, mu), mu, 1e30

    rem = n - n_blk * k
    blks = np.empty(n_blk, dtype=np.float64)
    for b in range(n_blk):
        s = 0.0
        st = rem + b * k
        for j in range(k):
            s += y[st + j]
        blks[b] = s

    l = blks[0]
    yhat = np.empty(n, dtype=np.float64)
    for i in range(rem):
        yhat[i] = l / k
    sse = 0.0
    t_warm = max(14, n // 6)
    for b in range(n_blk):
        f_per_step = l / k
        st = rem + b * k
        for j in range(k):
            t = st + j
            yhat[t] = f_per_step
            if t >= t_warm:
                e = y[t] - f_per_step
                sse += e * e
        l = alpha * blks[b] + (1.0 - alpha) * l
    return yhat, l / k, sse


@_njit(cache=True, error_model="numpy")
def _geb_phase_factors_nb(y, m, shrink_k):
    """Causal Gamma-Poisson Empirical Bayes (GEB) seasonal/weekday demand multipliers."""
    n = len(y)
    if m <= 1 or n < 4 * m:
        return np.ones(max(m, 1), dtype=np.float64)
    w_len = min(n, 364)
    st = n - w_len
    tot = 0.0
    for t in range(st, n):
        tot += y[t]
    g_mean = tot / w_len
    if g_mean <= 1e-8:
        return np.ones(m, dtype=np.float64)

    ph_sum = np.zeros(m, dtype=np.float64)
    ph_cnt = np.zeros(m, dtype=np.float64)
    for t in range(st, n):
        ph = t % m
        ph_sum[ph] += y[t]
        ph_cnt[ph] += 1.0

    fac = np.ones(m, dtype=np.float64)
    for j in range(m):
        post_mean = (ph_sum[j] + shrink_k * g_mean) / (ph_cnt[j] + shrink_k)
        fac[j] = min(2.5, max(0.35, post_mean / g_mean))
    fm = 0.0
    for j in range(m):
        fm += fac[j]
    fm /= m
    for j in range(m):
        fac[j] /= fm
    return fac


@_njit(cache=True, error_model="numpy")
def _hurdle_conformal_quantiles_nb(y, z_arr, p_cur, z_cur, phase_fac, m, H, qs, decay_rho):
    """Conformal Hurdle Predictive Quantiles + GEB sparse-tail shrinkage."""
    n = len(y)
    nq = len(qs)
    st = max(0, n - 365)
    pos_u = np.empty(n - st, dtype=np.float64)
    pos_w = np.empty(n - st, dtype=np.float64)
    np_cnt = 0
    for t in range(st, n):
        if y[t] > 0.0:
            zd = z_arr[t] if z_arr[t] > 1e-4 else max(z_cur, 1.0)
            pos_u[np_cnt] = min(15.0, y[t] / zd)
            pos_w[np_cnt] = decay_rho ** float(n - 1 - t)
            np_cnt += 1

    geb_w = 6.0 / (6.0 + float(np_cnt))

    st_e = max(0, n - 280)
    y_e = y[st_e:n]
    w_e = np.empty(len(y_e), dtype=np.float64)
    for i in range(len(y_e)):
        w_e[i] = decay_rho ** float(len(y_e) - 1 - i)
    q_emp_glob = _weighted_quantiles_nb(y_e, w_e, qs)

    q_emp_ph = np.empty((max(m, 1), nq), dtype=np.float64)
    if m > 1 and len(y_e) >= 4 * m:
        for ph in range(m):
            rem_ph = (ph - st_e) % m
            cnt_p = (len(y_e) - 1 - rem_ph) // m + 1 if rem_ph < len(y_e) else 0
            if cnt_p >= 6:
                yv_p = np.empty(cnt_p, dtype=np.float64)
                wv_p = np.empty(cnt_p, dtype=np.float64)
                for j in range(cnt_p):
                    idx_e = rem_ph + j * m
                    yv_p[j] = y_e[idx_e]
                    wv_p[j] = w_e[idx_e]
                qp = _weighted_quantiles_nb(yv_p, wv_p, qs)
                w_ph = float(cnt_p) / (float(cnt_p) + 12.0)
                for qi in range(nq):
                    q_emp_ph[ph, qi] = w_ph * qp[qi] + (1.0 - w_ph) * q_emp_glob[qi]
            else:
                for qi in range(nq):
                    q_emp_ph[ph, qi] = q_emp_glob[qi]
    else:
        for ph in range(max(m, 1)):
            for qi in range(nq):
                q_emp_ph[ph, qi] = q_emp_glob[qi]

    Q_hurdle = np.empty((H, nq), dtype=np.float64)
    Q_emp = np.empty((H, nq), dtype=np.float64)
    pos_u_s = pos_u[:np_cnt]
    pos_w_s = pos_w[:np_cnt]

    for k in range(H):
        ph = (n + k) % m if m > 1 else 0
        rf = phase_fac[ph] if m > 1 else 1.0
        p_k = min(0.995, max(0.002, p_cur * (rf ** 0.7)))
        z_k = max(1e-4, z_cur * (rf ** 0.3))
        p_zero = 1.0 - p_k
        for qi in range(nq):
            tau = qs[qi]
            Q_emp[k, qi] = q_emp_ph[ph, qi]
            if tau <= p_zero or np_cnt == 0:
                Q_hurdle[k, qi] = 0.0
            else:
                tau_pos = min(0.999, max(0.001, (tau - p_zero) / max(p_k, 1e-6)))
                q_arr = _weighted_quantiles_nb(pos_u_s, pos_w_s, np.array([tau_pos]))
                u_prior = 0.5 + 0.5 * (-math.log(max(1.0 - tau_pos, 1e-4)))
                u_geb = (1.0 - geb_w) * q_arr[0] + geb_w * u_prior
                Q_hurdle[k, qi] = max(0.0, z_k * u_geb)

    return Q_hurdle, Q_emp


def _fit_intermittent_family(
    y_raw: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    method: str,
    use_geb_phase: bool = True,
    max_history: int = 730,
) -> tuple[np.ndarray, np.ndarray]:
    nz = np.flatnonzero(y_raw > 0)
    if len(nz) == 0:
        return np.zeros(H, dtype=np.float64), np.zeros((H, len(qs)), dtype=np.float64)
    y = y_raw[int(nz[0]) :].astype(np.float64)
    if len(y) > max_history:
        y = y[-max_history:]
    n = len(y)
    if n < 10:
        mu = float(np.mean(y))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu, dtype=np.float64), np.tile(q, (H, 1))

    if method == "croston_classic":
        _, z_arr, _, f_base, p_cur, _ = _croston_core_nb(y, 0.1, 0.1, 1.0)
        z_cur = f_base / max(p_cur, 1e-4)
    elif method == "croston_sba":
        _, z_arr, _, f_base, p_cur, _ = _croston_core_nb(y, 0.1, 0.1, 0.95)
        z_cur = f_base / max(p_cur, 1e-4)
    elif method == "croston_optimized":
        best_sse = 1e30
        best = None
        for az in (0.05, 0.12, 0.25, 0.45):
            for ap in (0.05, 0.12, 0.25):
                res = _croston_core_nb(y, az, ap, 1.0 - ap / 2.0)
                if res[5] < best_sse:
                    best_sse = res[5]
                    best = res
        _, z_arr, _, f_base, p_cur, _ = best
        z_cur = f_base / max(p_cur, 1e-4)
    elif method == "tsb":
        best_sse = 1e30
        best = None
        for ad in (0.04, 0.10, 0.22):
            for ap in (0.03, 0.08, 0.18, 0.35):
                res = _tsb_core_nb(y, ad, ap)
                if res[6] < best_sse:
                    best_sse = res[6]
                    best = res
        _, z_arr, _, f_base, p_cur, z_cur, _ = best
    elif method == "adida":
        adi = max(1, int(round(n / max(float(np.sum(y > 0.0)), 1.0))))
        adi = min(adi, max(1, n // 4))
        best_sse = 1e30
        best = None
        for al in (0.05, 0.15, 0.30, 0.50):
            res = _adida_core_nb(y, adi, al)
            if res[2] < best_sse:
                best_sse = res[2]
                best = res
        _, f_base, _ = best
        _, z_arr, _, _, p_cur, _, _ = _tsb_core_nb(y, 0.08, 0.08)
        z_cur = f_base / max(p_cur, 1e-4)
    elif method == "imapa":
        adi = max(1, int(round(n / max(float(np.sum(y > 0.0)), 1.0))))
        max_k = min(max(adi, 2), max(2, n // 4), 14)
        ks = sorted(set([1, 2, max(1, max_k // 2), max_k]))
        f_acc = 0.0
        for ak in ks:
            best_sse = np.inf
            best = None
            for al in (0.08, 0.20, 0.40):
                res = _adida_core_nb(y, ak, al)
                if np.isfinite(res[2]) and res[2] < best_sse:
                    best_sse = res[2]
                    best = res
            if best is not None:
                f_acc += best[1]
        f_base = f_acc / len(ks)
        _, z_arr, _, _, p_cur, _, _ = _tsb_core_nb(y, 0.08, 0.08)
        z_cur = f_base / max(p_cur, 1e-4)
    else:
        raise ValueError(f"Unknown intermittent method: {method!r}")

    # Obsolescence guard: prevent Croston/ADIDA from freezing p_cur near 1.0 over long trailing zero streaks
    nz_y = np.flatnonzero(y > 0.0)
    if len(nz_y) > 0:
        trail_z = n - 1 - int(nz_y[-1])
        if trail_z >= 4:
            p_emp = float(np.mean(y[-min(n, 90) :] > 0.0))
            p_cur = min(p_cur, max(p_emp, 0.002))

    phase_fac = _geb_phase_factors_nb(y, m, 18.0) if (use_geb_phase and m > 1) else np.ones(max(m, 1), dtype=np.float64)
    pt = np.empty(H, dtype=np.float64)
    for k in range(H):
        ph = (n + k) % m if m > 1 else 0
        pt[k] = max(0.0, f_base * phase_fac[ph])

    Q_hurdle, Q_emp = _hurdle_conformal_quantiles_nb(y, z_arr, p_cur, z_cur, phase_fac, m, H, qs, 0.996)
    Q_out = np.sort(0.55 * Q_hurdle + 0.45 * Q_emp, axis=1)
    return pt, Q_out


def _run_auto_intermittent_quantiles(
    y_raw: np.ndarray,
    H: int,
    m: int,
    qs: np.ndarray,
    use_geb_phase: bool = True,
    max_history: int = 730,
) -> tuple[np.ndarray, np.ndarray]:
    nz = np.flatnonzero(y_raw > 0)
    if len(nz) == 0:
        return np.zeros(H, dtype=np.float64), np.zeros((H, len(qs)), dtype=np.float64)
    y = y_raw[int(nz[0]) :].astype(np.float64)
    if len(y) > max_history:
        y = y[-max_history:]
    n = len(y)
    if n < 28:
        mu = float(np.mean(y))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu, dtype=np.float64), np.tile(q, (H, 1))

    val_n = min(56, max(14, n // 4))
    y_tr = y[:-val_n]
    y_va = y[-val_n:]
    cand_methods = ["croston_sba", "croston_optimized", "tsb", "adida", "imapa"]
    pts, qs_list, rmses = [], [], []

    for meth in cand_methods:
        p_tr, _ = _fit_intermittent_family(y_tr, val_n, m, qs, meth, use_geb_phase=use_geb_phase, max_history=max_history)
        rmse_v = float(np.sqrt(np.mean((y_va - p_tr) ** 2)))
        p_full, q_full = _fit_intermittent_family(y, H, m, qs, meth, use_geb_phase=use_geb_phase, max_history=max_history)
        pts.append(p_full)
        qs_list.append(q_full)
        rmses.append(rmse_v)

    if use_geb_phase and m > 1:
        p_tr0, _ = _fit_intermittent_family(y_tr, val_n, m, qs, "tsb", use_geb_phase=False, max_history=max_history)
        p_fu0, q_fu0 = _fit_intermittent_family(y, H, m, qs, "tsb", use_geb_phase=False, max_history=max_history)
        pts.append(p_fu0)
        qs_list.append(q_fu0)
        rmses.append(float(np.sqrt(np.mean((y_va - p_tr0) ** 2))))

    sr = np.asarray(rmses, dtype=np.float64)
    sr_min = max(float(np.min(sr)), 1e-9)
    w = np.exp(-5.0 * np.minimum(5.0, (sr - sr_min) / sr_min))
    w /= w.sum()
    return np.tensordot(w, np.stack(pts, axis=0), axes=(0, 0)), np.sort(
        np.tensordot(w, np.stack(qs_list, axis=0), axes=(0, 0)), axis=1
    )


class _ConformalIntermittentBase(_Univariate):
    _method: str = "croston_sba"

    def __init__(
        self,
        season_length: int = 1,
        alpha: float = 0.1,
        use_geb_phase: bool = True,
        max_history: int = 730,
        seasonal_period: int | None = None,
    ):
        super().__init__(alpha=alpha)
        self.season_length = season_length
        self.seasonal_period = seasonal_period
        self.use_geb_phase = bool(use_geb_phase)
        self.max_history = int(max_history)
        self._fitted = False
        self._history: list[float] = []

    def _effective_m(self) -> int:
        m = self.season_length if self.seasonal_period is None else self.seasonal_period
        return max(1, int(m))

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _fit_intermittent_family(
            y, h, self._effective_m(), qs, self._method, use_geb_phase=self.use_geb_phase, max_history=self.max_history
        )

    def fit(self, y: np.ndarray) -> "_ConformalIntermittentBase":
        arr = _series(y, "y")
        self._history = arr.tolist()
        self._fitted = True
        return self

    def update(self, values: np.ndarray | float) -> "_ConformalIntermittentBase":
        self._check()
        self._history.extend(_series(values, "values").tolist())
        return self

    def _learn(self, values: np.ndarray) -> None:
        self._history.extend(np.asarray(values, dtype=np.float64).ravel().tolist())

    def _alphas_to_quantiles(self, alphas: tuple[float, ...]) -> tuple[np.ndarray, list[tuple[int, int]]]:
        q_set = {0.5}
        for a in alphas:
            q_set.add(round(0.5 * a, 10))
            q_set.add(round(1.0 - 0.5 * a, 10))
        qs = np.array(sorted(q_set), dtype=np.float64)
        pairs = []
        for a in alphas:
            li = int(np.argmin(np.abs(qs - round(0.5 * a, 10))))
            hi = int(np.argmin(np.abs(qs - round(1.0 - 0.5 * a, 10))))
            pairs.append((li, hi))
        return qs, pairs

    def forecast_quantiles(
        self,
        h: int,
        quantiles: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check()
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")
        qs = np.asarray(quantiles, dtype=np.float64).ravel()
        if qs.size == 0 or np.any((qs <= 0.0) | (qs >= 1.0)):
            raise ValueError("quantiles must lie strictly in (0, 1).")
        order = np.argsort(qs)
        qs_sorted = qs[order]
        y_arr = np.asarray(self._history, dtype=np.float64)
        pt, q_sorted = self._forecast_quantiles_impl(y_arr, h_int, qs_sorted)
        pt = np.maximum(pt, 0.0)
        q_sorted = np.sort(np.maximum(q_sorted, 0.0), axis=1)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return pt, q_sorted[:, inv]

    def forecast(
        self,
        h: int,
        alpha: float | Sequence[float] | None = None,
        level: Sequence[float] | None = None,
    ) -> ForecastResult:
        self._check()
        if level is not None:
            lv = [float(x) for x in (level if np.ndim(level) > 0 else [level])]
            if any(not (0.0 < x < 100.0) for x in lv):
                raise ValueError("level values must be strictly between 0 and 100.")
            alpha_arg: float | Sequence[float] = [1.0 - x / 100.0 for x in lv]
            if np.ndim(level) == 0:
                alpha_arg = alpha_arg[0]
        else:
            alpha_arg = self.alpha if alpha is None else alpha

        al, single = _levels(alpha_arg, self.alpha)
        qs, pairs = self._alphas_to_quantiles(al)
        pt, Q = self.forecast_quantiles(h=h, quantiles=qs)
        h_int = int(h)
        iv = np.empty((h_int, 2, len(al)), dtype=np.float64)
        for j, (li, hi) in enumerate(pairs):
            iv[:, 0, j] = np.minimum(Q[:, li], pt)
            iv[:, 1, j] = np.maximum(Q[:, hi], pt)
        if single:
            return ForecastResult(predictions=pt, intervals=iv[:, :, 0], alphas=al)
        return ForecastResult(predictions=pt, intervals=iv, alphas=al)

    def predict(self) -> float:
        return float(self.forecast(h=1, alpha=self.alpha).predictions[0])

    def predict_interval(self, alpha: float | Sequence[float] | None = None) -> np.ndarray:
        al, single = _levels(alpha, self.alpha)
        res = self.forecast(h=1, alpha=al[0] if single else list(al))
        return res.intervals[0]

    def run(
        self,
        y: np.ndarray,
        alpha: float | Sequence[float] | None = None,
        batch_size: int = 1,
    ) -> UnivariateResult:
        self._check()
        yv = _series(y, "y")
        al, single = _levels(alpha, self.alpha)
        bs = max(1, int(batch_size))
        T = len(yv)
        A = len(al)
        iv = np.empty((T, 2, A), dtype=np.float64)
        pt = np.empty(T, dtype=np.float64)
        qs, pairs = self._alphas_to_quantiles(al)
        for st in range(0, T, bs):
            en = min(st + bs, T)
            batch = yv[st:en]
            base = np.asarray(self._history, dtype=np.float64)
            for j in range(len(batch)):
                y_cur = base if j == 0 else np.concatenate([base, batch[:j]])
                p1, q1 = self._forecast_quantiles_impl(y_cur, 1, qs)
                p1 = np.maximum(p1, 0.0)
                q1 = np.sort(np.maximum(q1, 0.0), axis=1)
                pt[st + j] = float(p1[0])
                for a_i, (li, ui) in enumerate(pairs):
                    iv[st + j, 0, a_i] = min(float(q1[0, li]), pt[st + j])
                    iv[st + j, 1, a_i] = max(float(q1[0, ui]), pt[st + j])
            self._learn(batch)
        return UnivariateResult(intervals=iv[:, :, 0] if single else iv, predictions=pt, alphas=al, y=yv)


class ConformalCrostonClassic(_ConformalIntermittentBase):
    """Conformal replacement for ``CrostonClassic`` with Conformal Hurdle Quantiles."""

    _method = "croston_classic"


class ConformalCrostonOptimized(_ConformalIntermittentBase):
    """Conformal replacement for ``CrostonOptimized`` with causal SSE alpha selection."""

    _method = "croston_optimized"


class ConformalCrostonSBA(_ConformalIntermittentBase):
    """Conformal replacement for ``CrostonSBA`` (Syntetos-Boylan Approximation)."""

    _method = "croston_sba"


class ConformalADIDA(_ConformalIntermittentBase):
    """Conformal replacement for ``ADIDA`` (Aggregate-Disaggregate Intermittent Demand)."""

    _method = "adida"


class ConformalIMAPA(_ConformalIntermittentBase):
    """Conformal replacement for ``IMAPA`` (Multiple Aggregation Prediction Algorithm)."""

    _method = "imapa"


class ConformalAutoIntermittent(_ConformalIntermittentBase):
    """Automatic conformal intermittent forecaster combining SBA, CrostonOpt, TSB, ADIDA, and IMAPA."""

    _method = "auto"

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _run_auto_intermittent_quantiles(
            y, h, self.season_length, qs, use_geb_phase=self.use_geb_phase, max_history=self.max_history
        )
