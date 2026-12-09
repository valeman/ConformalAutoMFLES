"""Fast, distribution-free conformal replacers for the Auto* statistical suite.

Pure NumPy with optional Numba JIT acceleration (zero ``statsmodels``,
``statsforecast``, ``scipy``, or ``R`` dependencies). Every forecaster follows
the :class:`~pyconformal.univariate._Univariate` streaming interface
(``fit(y)``, ``predict()``, ``predict_interval(alpha)``, ``update(values)``,
``run(y, alpha, batch_size)``) plus non-mutating multi-step
``forecast(h, alpha=..., level=...)`` and ``forecast_quantiles(h, quantiles=...)``.

Classes
-------
* :class:`ConformalAutoARIMA` — Conformal automatic SARIMA combining exact
  multiplicative CSS Box-Jenkins SARIMA (Airline, seasonal ARMA, Box-Cox) and
  2-pass iterative Hannan-Rissanen SARIMA experts via original-scale causal
  multi-step CV Hedge aggregation and horizon-specific conformal quantiles.
* :class:`ConformalAutoTheta` — Conformal automatic Dynamic Optimized Theta
  (Fiorucci et al. 2016: ``STM``/``OTM``/``DSTM``/``DOTM``) with damped drift,
  automatic additive/multiplicative/log seasonal decomposition, and horizon-k
  conformal quantiles.
* :class:`ConformalAutoMFLES` — Conformal stagewise boosted MFLES
  (piecewise-linear trend + single/multi-seasonal Fourier harmonics +
  Huber-reweighted residual boosting + SES/AR(1) smoother) with expanding-origin
  multi-step conformal quantiles.
* :class:`ConformalAutoTBATS` — Conformal orthogonal innovation-form TBATS
  (De Livera, Hyndman & Snyder 2011: Trigonometric single/multi-seasonality,
  Box-Cox transformation, ARMA error state, damped trend) with analytical
  multi-step rollouts and horizon-k conformal quantiles.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ._base import ForecastResult, UnivariateResult, _levels, _series, _Univariate
from ._intermittent import _fit_intermittent_family, _weighted_quantiles_nb

__all__ = [
    "ConformalAutoARIMA",
    "ConformalAutoTheta",
    "ConformalAutoMFLES",
    "ConformalAutoTBATS",
    "ConformalAutoForecast",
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


# ----------------------------------------------------------- Shared numeric kernels


if _HAS_NUMBA:

    @_njit(cache=True, error_model="numpy")
    def _col_quantiles_nb(mat, n_rows, qs):
        H = mat.shape[1]
        nq = len(qs)
        out = np.empty((H, nq), dtype=np.float64)
        buf = np.empty(n_rows, dtype=np.float64)
        for k in range(H):
            for i in range(n_rows):
                buf[i] = mat[i, k]
            buf.sort()
            for qi in range(nq):
                pos = qs[qi] * (n_rows - 1)
                lo = int(pos)
                hi = lo + 1 if lo + 1 < n_rows else lo
                frac = pos - lo
                out[k, qi] = buf[lo] * (1.0 - frac) + buf[hi] * frac
        return out

    @_njit(cache=True, error_model="numpy")
    def _vec_quantiles_nb(vec, qs):
        n = len(vec)
        buf = vec.copy()
        buf.sort()
        nq = len(qs)
        out = np.empty(nq, dtype=np.float64)
        for qi in range(nq):
            pos = qs[qi] * (n - 1)
            lo = int(pos)
            hi = lo + 1 if lo + 1 < n else lo
            frac = pos - lo
            out[qi] = buf[lo] * (1.0 - frac) + buf[hi] * frac
        return out

    @_njit(cache=True, error_model="numpy")
    def _solve_ridge_nb(X, y, lam):
        """Solve (X^T X + lam * I) w = X^T y via partial-pivoting Gaussian elimination."""
        n, p = X.shape
        A = np.zeros((p, p), dtype=np.float64)
        b = np.zeros(p, dtype=np.float64)
        for i in range(n):
            yi = y[i]
            for j in range(p):
                xij = X[i, j]
                b[j] += xij * yi
                for k in range(j, p):
                    A[j, k] += xij * X[i, k]
        for j in range(p):
            A[j, j] += lam
            for k in range(j + 1, p):
                A[k, j] = A[j, k]
        w = np.zeros(p, dtype=np.float64)
        for i in range(p):
            piv = i
            maxv = abs(A[i, i])
            for r in range(i + 1, p):
                v = abs(A[r, i])
                if v > maxv:
                    maxv = v
                    piv = r
            if maxv < 1e-12:
                continue
            if piv != i:
                for c in range(i, p):
                    tmp = A[i, c]
                    A[i, c] = A[piv, c]
                    A[piv, c] = tmp
                tmp = b[i]
                b[i] = b[piv]
                b[piv] = tmp
            diag = A[i, i]
            for r in range(i + 1, p):
                fac = A[r, i] / diag
                for c in range(i + 1, p):
                    A[r, c] -= fac * A[i, c]
                b[r] -= fac * b[i]
        for i in range(p - 1, -1, -1):
            if abs(A[i, i]) < 1e-12:
                w[i] = 0.0
                continue
            s = b[i]
            for c in range(i + 1, p):
                s -= A[i, c] * w[c]
            w[i] = s / A[i, i]
        return w

else:

    def _col_quantiles_nb(mat, n_rows, qs):
        return np.quantile(mat[:n_rows], qs, axis=0).T.astype(np.float64, copy=False)

    def _vec_quantiles_nb(vec, qs):
        return np.quantile(vec, qs).astype(np.float64, copy=False)

    def _solve_ridge_nb(X, y, lam):
        p = X.shape[1]
        A = X.T @ X
        A[np.diag_indices(p)] += lam
        rhs = X.T @ y
        try:
            return np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, rhs, rcond=None)[0]


if _HAS_NUMBA:

    @_njit(cache=True, error_model="numpy")
    def _col_quantiles_recency_geb_nb(mat, n_rows, qs, rho_center, tail_blend):
        H = mat.shape[1]
        nq = len(qs)
        out = np.empty((H, nq), dtype=np.float64)
        w_rec = np.empty(n_rows, dtype=np.float64)
        for i in range(n_rows):
            w_rec[i] = rho_center ** float(n_rows - 1 - i)
        col = np.empty(n_rows, dtype=np.float64)
        for k in range(H):
            for i in range(n_rows):
                col[i] = mat[i, k]
            q_unw = _vec_quantiles_nb(col, qs)
            q_rec = _weighted_quantiles_nb(col, w_rec, qs)
            for qi in range(nq):
                tau = qs[qi]
                tail_fac = 0.25 / max(tau * (1.0 - tau), 0.005)
                w_unw = (tail_blend * (tail_fac - 1.0)) / (10.0 + tail_blend * (tail_fac - 1.0))
                w_unw = min(0.95, max(0.0, w_unw))
                out[k, qi] = w_unw * q_unw[qi] + (1.0 - w_unw) * q_rec[qi]
        return out

else:

    def _col_quantiles_recency_geb_nb(mat, n_rows, qs, rho_center, tail_blend):
        sub = mat[:n_rows]
        H = sub.shape[1]
        nq = len(qs)
        q_unw = np.quantile(sub, qs, axis=0).T
        w_rec = rho_center ** np.arange(n_rows - 1, -1, -1, dtype=np.float64)
        q_rec = np.empty((H, nq), dtype=np.float64)
        for k in range(H):
            q_rec[k] = _weighted_quantiles_nb(sub[:, k], w_rec, qs)
        tail_fac = 0.25 / np.maximum(qs * (1.0 - qs), 0.005)
        w_unw = np.clip((tail_blend * (tail_fac - 1.0)) / (10.0 + tail_blend * (tail_fac - 1.0)), 0.0, 0.95)
        return w_unw[None, :] * q_unw + (1.0 - w_unw[None, :]) * q_rec


@_njit(cache=True, error_model="numpy")
def _boxcox_fwd_nb(y, lam):
    n = len(y)
    out = np.empty(n, dtype=np.float64)
    if abs(lam) < 1e-6:
        for i in range(n):
            v = y[i] if y[i] > 1e-8 else 1e-8
            out[i] = math.log(v)
    elif abs(lam - 1.0) < 1e-6:
        for i in range(n):
            out[i] = y[i]
    else:
        for i in range(n):
            v = y[i] if y[i] > 1e-8 else 1e-8
            out[i] = (v ** lam - 1.0) / lam
    return out


def _boxcox_inv_arr(z: np.ndarray, lam: float) -> np.ndarray:
    if abs(lam) < 1e-6:
        return np.exp(np.clip(z, -15.0, 20.0))
    if abs(lam - 1.0) < 1e-6:
        return z.copy()
    val = np.maximum(lam * z + 1.0, 1e-8)
    return np.minimum(1e12, np.power(val, 1.0 / lam))


def _aggregate_conformal_experts(
    y: np.ndarray,
    H: int,
    quantiles: np.ndarray,
    experts: list[tuple],
    pos: bool,
    use_scale: bool,
    temp: float = 4.5,
    rho_center: float = 0.993,
    tail_blend: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine candidate experts via strictly causal original-scale multi-step CV Hedge."""
    qs = np.asarray(quantiles, dtype=np.float64)
    u = qs[None, :]
    med_idx = int(np.argmin(np.abs(qs - 0.5)))

    q_list: list[np.ndarray] = []
    pt_list: list[np.ndarray] = []
    pl_scores: list[float] = []
    rmse_scores: list[float] = []

    for f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, t_rec_start, lam, is_mult in experts:
        if n_rec < 16 or not np.all(np.isfinite(f_out)):
            continue
        if rho_center < 1.0:
            qv_all = _col_quantiles_recency_geb_nb(z_mat, n_rec, qs, rho_center, tail_blend)
        else:
            qv_all = _col_quantiles_nb(z_mat, n_rec, qs)
        mult_out = np.maximum(np.abs(f_out), 1e-6) if is_mult else np.full(H, sc_last)
        q_exp = f_out[:, None] + mult_out[:, None] * qv_all
        if abs(lam - 1.0) > 1e-6:
            q_exp = _boxcox_inv_arr(q_exp, lam)
            pt_raw = _boxcox_inv_arr(f_out, lam)
        else:
            pt_raw = f_out.copy()
        if pos:
            q_exp = np.maximum(q_exp, 0.0)
            pt_raw = np.maximum(pt_raw, 0.0)
        q_exp = np.sort(q_exp, axis=1)
        pt_exp = pt_raw if not use_scale else (0.75 * pt_raw + 0.25 * q_exp[:, med_idx])

        cv_n = min(max(n_rec // 3, 6), 42)
        if n_rec - cv_n < 8:
            continue
        if rho_center < 1.0:
            q_tr_all = _col_quantiles_recency_geb_nb(z_mat, n_rec - cv_n, qs, rho_center, tail_blend)
        else:
            q_tr_all = _col_quantiles_nb(z_mat, n_rec - cv_n, qs)
        f_val = f_mat[n_rec - cv_n : n_rec]
        m_val = np.maximum(np.abs(f_val), 1e-6) if is_mult else sc_hist[n_rec - cv_n : n_rec, None]
        q_val = f_val[:, :, None] + m_val[:, :, None] * q_tr_all[None, :, :]
        p_val = f_val
        if abs(lam - 1.0) > 1e-6:
            q_val = _boxcox_inv_arr(q_val, lam)
            p_val = _boxcox_inv_arr(p_val, lam)
        if pos:
            q_val = np.maximum(q_val, 0.0)
            p_val = np.maximum(p_val, 0.0)
        st_v = t_rec_start + (n_rec - cv_n)
        idx_mat = st_v + np.arange(cv_n)[:, None] + np.arange(H)[None, :]
        if idx_mat.max() >= len(y):
            continue
        y_val = y[idx_mat]
        d_val = y_val[:, :, None] - q_val
        cv_pl = float(np.mean(np.where(d_val >= 0.0, u[None, :, :] * d_val, (u[None, :, :] - 1.0) * d_val)))
        p_eval = p_val if not use_scale else (0.75 * p_val + 0.25 * q_val[:, :, med_idx])
        cv_rmse = float(np.sqrt(np.mean((y_val - p_eval) ** 2)))
        if not (np.isfinite(cv_pl) and np.isfinite(cv_rmse)):
            continue
        q_list.append(q_exp)
        pt_list.append(pt_exp)
        pl_scores.append(cv_pl)
        rmse_scores.append(cv_rmse)

    if not q_list:
        mu = float(np.mean(y[-min(len(y), 28) :]))
        q = _vec_quantiles_nb(y[-min(len(y), 180) :], qs)
        return np.full(H, mu), np.tile(q, (H, 1))

    sp = np.asarray(pl_scores, dtype=np.float64)
    sp_min = max(float(np.min(sp)), 1e-9)
    wp = np.exp(-temp * np.minimum(5.0, (sp - sp_min) / sp_min))
    wp /= wp.sum()

    sr = np.asarray(rmse_scores, dtype=np.float64)
    sr_min = max(float(np.min(sr)), 1e-9)
    wr = np.exp(-temp * np.minimum(5.0, (sr - sr_min) / sr_min))
    wr /= wr.sum()

    Q_agg = np.tensordot(wp, np.stack(q_list, axis=0), axes=(0, 0))
    P_agg = np.tensordot(wr, np.stack(pt_list, axis=0), axes=(0, 0))
    return P_agg, np.sort(Q_agg, axis=1)


# ----------------------------------------------------------- 1. ConformalAutoARIMA kernels


@_njit(cache=True, error_model="numpy")
def _airline_css_ms_nb(y, m, d, D, phi1, th1, Th1, drift_flag, huber_k, H, use_scale):
    """Exact CSS multiplicative SARIMA(1,d,1)(0,D,1)_m with analytical H-step rollouts."""
    n = len(y)
    off = d + D * m
    if n - off < max(24, H + 16):
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 0, 1e30, False

    z = np.zeros(n, dtype=np.float64)
    for t in range(off, n):
        if d == 1 and D == 0:
            z[t] = y[t] - y[t - 1]
        elif d == 0 and D == 1:
            z[t] = y[t] - y[t - m]
        elif d == 1 and D == 1:
            z[t] = y[t] - y[t - 1] - y[t - m] + y[t - m - 1]
        else:
            z[t] = y[t]

    c0 = 0.0
    if drift_flag:
        st_c = max(off, n // 2)
        s_z = 0.0
        for t in range(st_c, n):
            s_z += z[t]
        c0 = (s_z / max(n - st_c, 1)) * (1.0 - phi1)

    eps = np.zeros(n, dtype=np.float64)
    d0 = 0.0
    for i in range(1, min(n, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(min(n, 30) - 1, 1), 1e-4)
    run_ad = 0.0
    nz_sum = 0.0
    nz_cnt = 0

    st2 = off + max(m + 1, 2)
    t_warm = max(st2 + m, 3 * m + off) if m > 1 else max(st2 + 6, 16)
    if n - H - t_warm < 20:
        t_warm = max(st2 + 4, 2 * m + off)
    n_orig = max(0, n - H - t_warm)
    max_orig = min(n_orig, 260)
    t_rec_start = n - H - max_orig

    z_mat = np.empty((max(max_orig, 1), H), dtype=np.float64)
    f_mat = np.empty((max(max_orig, 1), H), dtype=np.float64)
    sc_hist = np.empty(max(max_orig, 1), dtype=np.float64)
    z_fut = np.empty(H, dtype=np.float64)
    y_fut = np.empty(H, dtype=np.float64)
    rec_i = 0
    loss_1 = 0.0
    th_prod = th1 * Th1

    for t in range(n):
        run_mad = (run_ad / t) if t > 0 else sc_e
        nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
        sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
        sc_huber = sc_e if sc_e > sc_floor else sc_floor
        sc_cur = sc_huber if use_scale else 1.0

        if H > 0 and max_orig > 0 and t >= t_rec_start and t < n - H and rec_i < max_orig:
            sc_hist[rec_i] = sc_cur
            for k in range(H):
                tk = t + k
                pz = c0 + phi1 * (z[tk - 1] if (tk - 1) < t else z_fut[k - 1])
                if tk - 1 < t:
                    pz += th1 * eps[tk - 1]
                if m > 1 and tk - m < t:
                    pz += Th1 * eps[tk - m]
                if m > 1 and tk - m - 1 < t:
                    pz += th_prod * eps[tk - m - 1]
                z_fut[k] = pz
                if d == 0 and D == 0:
                    yk = pz
                elif d == 1 and D == 0:
                    yk = (y[tk - 1] if (tk - 1) < t else y_fut[k - 1]) + pz
                elif d == 0 and D == 1:
                    yk = (y[tk - m] if (tk - m) < t else y_fut[k - m]) + pz
                else:
                    yk = (
                        (y[tk - 1] if (tk - 1) < t else y_fut[k - 1])
                        + (y[tk - m] if (tk - m) < t else y_fut[k - m])
                        - (y[tk - m - 1] if (tk - m - 1) < t else y_fut[k - m - 1])
                        + pz
                    )
                y_fut[k] = yk
                f_mat[rec_i, k] = yk
                z_mat[rec_i, k] = (y[tk] - yk) / sc_cur
            rec_i += 1

        if t >= st2:
            pz = c0 + phi1 * z[t - 1] + th1 * eps[t - 1]
            if m > 1:
                pz += Th1 * eps[t - m] + th_prod * eps[t - m - 1]
            e = z[t] - pz
            if not np.isfinite(e) or abs(e) > 1e12:
                return np.zeros(H), z_mat, f_mat, sc_hist, 0, sc_cur, t_rec_start, 1e30, False
            if t >= t_warm:
                loss_1 += e * e
            e_clip = e
            hk_eff = huber_k if huber_k > 0.0 else 6.0
            cap = hk_eff * sc_huber
            if e_clip > cap:
                e_clip = cap
            elif e_clip < -cap:
                e_clip = -cap
            eps[t] = e_clip
            sc_e = max(0.10 * min(abs(e), 4.0 * sc_huber) + 0.90 * sc_e, sc_floor)

        if t > 0:
            run_ad += abs(y[t] - y[t - 1])
        if abs(y[t]) > 0.0:
            nz_sum += abs(y[t])
            nz_cnt += 1

    run_mad = (run_ad / n) if n > 0 else sc_e
    nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
    sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
    sc_last = (sc_e if sc_e > sc_floor else sc_floor) if use_scale else 1.0

    f_out = np.empty(H, dtype=np.float64)
    for k in range(H):
        tk = n + k
        pz = c0 + phi1 * (z[tk - 1] if (tk - 1) < n else z_fut[k - 1])
        if tk - 1 < n:
            pz += th1 * eps[tk - 1]
        if m > 1 and tk - m < n:
            pz += Th1 * eps[tk - m]
        if m > 1 and tk - m - 1 < n:
            pz += th_prod * eps[tk - m - 1]
        z_fut[k] = pz
        if d == 0 and D == 0:
            yk = pz
        elif d == 1 and D == 0:
            yk = (y[tk - 1] if (tk - 1) < n else f_out[k - 1]) + pz
        elif d == 0 and D == 1:
            yk = (y[tk - m] if (tk - m) < n else f_out[k - m]) + pz
        else:
            yk = (
                (y[tk - 1] if (tk - 1) < n else f_out[k - 1])
                + (y[tk - m] if (tk - m) < n else f_out[k - m])
                - (y[tk - m - 1] if (tk - m - 1) < n else f_out[k - m - 1])
                + pz
            )
        f_out[k] = yk
    return f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, t_rec_start, loss_1, True


@_njit(cache=True, error_model="numpy")
def _fit_airline_css_nb(y, m, d, D, allow_ar, drift_flag, huber_k, H, use_scale):
    phi_g = np.array([-0.35, 0.0, 0.45, 0.80]) if allow_ar else np.array([0.0])
    th_g = np.array([-0.82, -0.55, -0.25, 0.20])
    Th_g = np.array([-0.82, -0.55, -0.25, 0.15]) if m > 1 else np.array([0.0])
    best_l = 1e30
    bp = 0.0
    bt = -0.55
    bT = -0.55
    found = False
    for ip in range(len(phi_g)):
        for it in range(len(th_g)):
            for iT in range(len(Th_g)):
                _, _, _, _, _, _, _, lv, ok = _airline_css_ms_nb(
                    y, m, d, D, phi_g[ip], th_g[it], Th_g[iT], drift_flag, huber_k, 0, use_scale
                )
                if ok and lv < best_l:
                    best_l = lv
                    bp = phi_g[ip]
                    bt = th_g[it]
                    bT = Th_g[iT]
                    found = True
    if not found:
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 0, False
    f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, t_rec_start, _, ok = _airline_css_ms_nb(
        y, m, d, D, bp, bt, bT, drift_flag, huber_k, H, use_scale
    )
    return f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, t_rec_start, ok


@_njit(cache=True, error_model="numpy")
def _sarima_hr_ms_nb(y, m, d, D, p, q, P, Q, include_const, ridge_lam, huber_k, H, use_scale):
    """2-pass iterative Hannan-Rissanen SARIMA(p,d,q)(P,D,Q)_m with analytical H-step rollouts."""
    n = len(y)
    off = d + D * m
    if n - off < max(24, H + 16):
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 0, False

    z = np.empty(n, dtype=np.float64)
    for t in range(n):
        if t < off:
            z[t] = 0.0
        elif d == 1 and D == 0:
            z[t] = y[t] - y[t - 1]
        elif d == 0 and D == 1:
            z[t] = y[t] - y[t - m]
        elif d == 1 and D == 1:
            z[t] = y[t] - y[t - 1] - y[t - m] + y[t - m - 1]
        else:
            z[t] = y[t]

    eps_hat = np.zeros(n, dtype=np.float64)
    if q > 0 or Q > 0:
        ar_lags = np.empty(14, dtype=np.int64)
        n_al = 0
        max_short = min(8, max(2, (n - off) // 10))
        for k in range(1, max_short + 1):
            ar_lags[n_al] = k
            n_al += 1
        if m > 1 and m > max_short and off + m + 16 < n:
            ar_lags[n_al] = m
            n_al += 1
            if off + m + 1 + 16 < n:
                ar_lags[n_al] = m + 1
                n_al += 1
            if off + 2 * m + 16 < n:
                ar_lags[n_al] = 2 * m
                n_al += 1
        max_lag1 = 0
        for j in range(n_al):
            if ar_lags[j] > max_lag1:
                max_lag1 = ar_lags[j]
        st1 = off + max_lag1
        n_rows1 = n - st1
        if n_rows1 >= n_al + 6:
            X1 = np.empty((n_rows1, n_al + 1), dtype=np.float64)
            y1 = np.empty(n_rows1, dtype=np.float64)
            for i in range(n_rows1):
                t = st1 + i
                X1[i, 0] = 1.0
                for j in range(n_al):
                    X1[i, j + 1] = z[t - ar_lags[j]]
                y1[i] = z[t]
            w1 = _solve_ridge_nb(X1, y1, ridge_lam * 2.0)
            for t in range(st1, n):
                pred = w1[0]
                for j in range(n_al):
                    pred += w1[j + 1] * z[t - ar_lags[j]]
                eps_hat[t] = z[t] - pred

    z_lags = np.empty(16, dtype=np.int64)
    nz_l = 0
    for j in range(1, p + 1):
        z_lags[nz_l] = j
        nz_l += 1
    if m > 1:
        for s in range(1, P + 1):
            lag = s * m
            dup = False
            for u in range(nz_l):
                if z_lags[u] == lag:
                    dup = True
            if not dup:
                z_lags[nz_l] = lag
                nz_l += 1
            if p >= 1:
                lag2 = s * m + 1
                dup2 = False
                for u in range(nz_l):
                    if z_lags[u] == lag2:
                        dup2 = True
                if not dup2:
                    z_lags[nz_l] = lag2
                    nz_l += 1

    e_lags = np.empty(12, dtype=np.int64)
    ne_l = 0
    for j in range(1, q + 1):
        e_lags[ne_l] = j
        ne_l += 1
    if m > 1:
        for s in range(1, Q + 1):
            lag = s * m
            dup = False
            for u in range(ne_l):
                if e_lags[u] == lag:
                    dup = True
            if not dup:
                e_lags[ne_l] = lag
                ne_l += 1
            if q >= 1:
                lag2 = s * m + 1
                dup2 = False
                for u in range(ne_l):
                    if e_lags[u] == lag2:
                        dup2 = True
                if not dup2:
                    e_lags[ne_l] = lag2
                    ne_l += 1

    max_lag = 1
    for j in range(nz_l):
        if z_lags[j] > max_lag:
            max_lag = z_lags[j]
    for j in range(ne_l):
        if e_lags[j] > max_lag:
            max_lag = e_lags[j]

    st2 = off + max_lag
    if n - st2 < max(20, H + 12):
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 0, False

    n_feat = (1 if include_const else 0) + nz_l + ne_l
    if n_feat == 0:
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 0, False

    n_rows2 = n - st2
    z_var = 0.0
    for t in range(st2, n):
        z_var += z[t] * z[t]
    z_var = max(z_var / max(n_rows2, 1), 1e-6)
    lam_eff = ridge_lam * z_var * 0.4

    X2 = np.empty((n_rows2, n_feat), dtype=np.float64)
    y2 = np.empty(n_rows2, dtype=np.float64)
    ar_w = np.empty(nz_l, dtype=np.float64)
    ma_w = np.empty(ne_l, dtype=np.float64)
    c0 = 0.0
    off_c = 1 if include_const else 0

    n_passes = 2 if ne_l > 0 else 1
    for ipass in range(n_passes):
        for i in range(n_rows2):
            t = st2 + i
            col = 0
            if include_const:
                X2[i, col] = 1.0
                col += 1
            for j in range(nz_l):
                X2[i, col] = z[t - z_lags[j]]
                col += 1
            for j in range(ne_l):
                X2[i, col] = eps_hat[t - e_lags[j]]
                col += 1
            y2[i] = z[t]
        w = _solve_ridge_nb(X2, y2, lam_eff)
        c0 = w[0] if include_const else 0.0
        ar_l1 = 0.0
        ma_l1 = 0.0
        for j in range(nz_l):
            ar_w[j] = w[off_c + j]
            ar_l1 += abs(ar_w[j])
        for j in range(ne_l):
            ma_w[j] = w[off_c + nz_l + j]
            ma_l1 += abs(ma_w[j])
        if ar_l1 > 1.75:
            sc = 1.75 / ar_l1
            for j in range(nz_l):
                ar_w[j] *= sc
        if ma_l1 > 1.15:
            sc = 1.15 / ma_l1
            for j in range(ne_l):
                ma_w[j] *= sc
        if ipass + 1 < n_passes:
            eps_tmp = np.zeros(n, dtype=np.float64)
            z_std = math.sqrt(z_var)
            for t in range(st2, n):
                pz = c0
                for j in range(nz_l):
                    pz += ar_w[j] * z[t - z_lags[j]]
                for j in range(ne_l):
                    pz += ma_w[j] * eps_tmp[t - e_lags[j]]
                et = z[t] - pz
                if et > 5.0 * z_std:
                    et = 5.0 * z_std
                elif et < -5.0 * z_std:
                    et = -5.0 * z_std
                eps_tmp[t] = et
            eps_hat = eps_tmp

    eps_rec = np.zeros(n, dtype=np.float64)
    d0 = 0.0
    for i in range(1, min(n, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(min(n, 30) - 1, 1), 1e-4)
    run_ad = 0.0
    nz_sum = 0.0
    nz_cnt = 0

    t_warm = max(st2 + 4, 2 * m + off)
    n_orig = max(0, n - H - t_warm)
    max_orig = min(n_orig, 260)
    t_rec_start = n - H - max_orig

    z_mat = np.empty((max(max_orig, 1), H), dtype=np.float64)
    f_mat = np.empty((max(max_orig, 1), H), dtype=np.float64)
    sc_hist = np.empty(max(max_orig, 1), dtype=np.float64)
    rec_i = 0

    z_fut = np.empty(H, dtype=np.float64)
    y_fut = np.empty(H, dtype=np.float64)

    for t in range(n):
        run_mad = (run_ad / t) if t > 0 else sc_e
        nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
        sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
        sc_huber = sc_e if sc_e > sc_floor else sc_floor
        sc_cur = sc_huber if use_scale else 1.0

        if max_orig > 0 and t >= t_rec_start and t < n - H and rec_i < max_orig:
            sc_hist[rec_i] = sc_cur
            for k in range(H):
                tk = t + k
                pred_z = c0
                for j in range(nz_l):
                    idx_l = tk - z_lags[j]
                    pred_z += ar_w[j] * (z[idx_l] if idx_l < t else z_fut[idx_l - t])
                for j in range(ne_l):
                    idx_l = tk - e_lags[j]
                    if idx_l < t:
                        pred_z += ma_w[j] * eps_rec[idx_l]
                z_fut[k] = pred_z
                if d == 0 and D == 0:
                    yk = pred_z
                elif d == 1 and D == 0:
                    yk = (y[tk - 1] if (tk - 1) < t else y_fut[k - 1]) + pred_z
                elif d == 0 and D == 1:
                    yk = (y[tk - m] if (tk - m) < t else y_fut[k - m]) + pred_z
                else:
                    yk = (
                        (y[tk - 1] if (tk - 1) < t else y_fut[k - 1])
                        + (y[tk - m] if (tk - m) < t else y_fut[k - m])
                        - (y[tk - m - 1] if (tk - m - 1) < t else y_fut[k - m - 1])
                        + pred_z
                    )
                if not np.isfinite(yk) or abs(yk) > 1e12:
                    return np.zeros(H), z_mat, f_mat, sc_hist, 0, sc_cur, t_rec_start, False
                y_fut[k] = yk
                f_mat[rec_i, k] = yk
                z_mat[rec_i, k] = (y[tk] - yk) / sc_cur
            rec_i += 1

        if t >= st2:
            pred_z = c0
            for j in range(nz_l):
                pred_z += ar_w[j] * z[t - z_lags[j]]
            for j in range(ne_l):
                pred_z += ma_w[j] * eps_rec[t - e_lags[j]]
            e = z[t] - pred_z
            if not np.isfinite(e) or abs(e) > 1e12:
                return np.zeros(H), z_mat, f_mat, sc_hist, 0, sc_cur, t_rec_start, False
            e_clip = e
            hk_eff = huber_k if huber_k > 0.0 else 6.0
            cap = hk_eff * sc_huber
            if e_clip > cap:
                e_clip = cap
            elif e_clip < -cap:
                e_clip = -cap
            eps_rec[t] = e_clip
            sc_e = max(0.10 * min(abs(e), 4.0 * sc_huber) + 0.90 * sc_e, sc_floor)

        if t > 0:
            run_ad += abs(y[t] - y[t - 1])
        if abs(y[t]) > 0.0:
            nz_sum += abs(y[t])
            nz_cnt += 1

    run_mad = (run_ad / n) if n > 0 else sc_e
    nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
    sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
    sc_last = (sc_e if sc_e > sc_floor else sc_floor) if use_scale else 1.0

    f_out = np.empty(H, dtype=np.float64)
    for k in range(H):
        tk = n + k
        pred_z = c0
        for j in range(nz_l):
            idx_l = tk - z_lags[j]
            pred_z += ar_w[j] * (z[idx_l] if idx_l < n else z_fut[idx_l - n])
        for j in range(ne_l):
            idx_l = tk - e_lags[j]
            if idx_l < n:
                pred_z += ma_w[j] * eps_rec[idx_l]
        z_fut[k] = pred_z
        if d == 0 and D == 0:
            yk = pred_z
        elif d == 1 and D == 0:
            yk = (y[tk - 1] if (tk - 1) < n else f_out[k - 1]) + pred_z
        elif d == 0 and D == 1:
            yk = (y[tk - m] if (tk - m) < n else f_out[k - m]) + pred_z
        else:
            yk = (
                (y[tk - 1] if (tk - 1) < n else f_out[k - 1])
                + (y[tk - m] if (tk - m) < n else f_out[k - m])
                - (y[tk - m - 1] if (tk - m - 1) < n else f_out[k - m - 1])
                + pred_z
            )
        if not np.isfinite(yk) or abs(yk) > 1e12:
            return np.zeros(H), z_mat, f_mat, sc_hist, 0, sc_last, t_rec_start, False
        f_out[k] = yk

    return f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, t_rec_start, True


def _run_autoarima_quantiles(y_raw: np.ndarray, H: int, m: int, qs: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    y = y_raw[-max_len:] if len(y_raw) > max_len else y_raw
    n = len(y)
    if n < max(16, H + 8):
        mu = float(np.mean(y[-min(n, 14) :]))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu), np.tile(q, (H, 1))

    pos = float(np.min(y)) >= 0.0
    strict_pos = float(np.min(y)) > 0.0
    zero_frac = float(np.mean(y <= 0.0))
    use_scale = zero_frac < 0.15

    # Wave 1A Reflexio/GEPA win: on intermittent non-negative series, route to Conformal Hurdle
    # (SBA + TSB + IMAPA) to avoid differenced ARIMA unit-root drift on sparse zero-inflated SKUs.
    if pos and zero_frac >= 0.15:
        p1, q1 = _fit_intermittent_family(y, H, m, qs, "croston_sba", True, max_len)
        p2, q2 = _fit_intermittent_family(y, H, m, qs, "tsb", True, max_len)
        p3, q3 = _fit_intermittent_family(y, H, m, qs, "imapa", True, max_len)
        return np.maximum(0.40 * p1 + 0.30 * p2 + 0.30 * p3, 0.0), np.sort(
            np.maximum(0.35 * q1 + 0.35 * q2 + 0.30 * q3, 0.0), axis=1
        )

    experts: list[tuple] = []
    css_specs: list[tuple[int, int, bool, bool, float, float]] = [
        (1, 0, True, True, 0.0, 1.0),
        (1, 0, True, False, 4.5, 1.0),
    ]
    if m > 1 and n >= 2 * m + H + 12:
        css_specs.extend([
            (1, 1, False, False, 0.0, 1.0),
            (1, 1, True, False, 0.0, 1.0),
            (1, 1, True, False, 4.5, 1.0),
            (0, 1, True, True, 0.0, 1.0),
            (0, 1, True, False, 0.0, 1.0),
        ])
    if strict_pos and m > 1 and n >= 2 * m + H + 12:
        css_specs.extend([
            (1, 1, False, False, 0.0, 0.0),
            (1, 1, True, False, 0.0, 0.0),
            (0, 1, True, True, 0.0, 0.0),
            (0, 1, True, False, 0.0, 0.0),
            (1, 1, False, False, 0.0, 0.5),
        ])
    elif strict_pos:
        css_specs.append((1, 0, True, True, 0.0, 0.0))

    for d, D, a_ar, dr, hk, lam in css_specs:
        yw = _boxcox_fwd_nb(y, lam)
        res = _fit_airline_css_nb(yw, m, d, D, a_ar, dr, hk, H, use_scale)
        if res[-1] and res[4] >= 16:
            experts.append((res[0], res[1], res[2], res[3], res[4], res[5], res[6], lam, False))

    hr_specs = [(1, 0, 2, 1, 1 if m > 1 else 0, 0, True, 1.0), (0, 0, 2, 1, 1 if m > 1 else 0, 0, True, 1.0)]
    if strict_pos:
        hr_specs.append((1, 0, 2, 1, 1 if m > 1 else 0, 0, True, 0.0))
    for d, D, p, q, P, Q, ic, lam in hr_specs:
        yw = _boxcox_fwd_nb(y, lam)
        res = _sarima_hr_ms_nb(yw, m, d, D, p, q, P, Q, ic, 0.03, 4.5, H, use_scale)
        if res[-1] and res[4] >= 16:
            experts.append((res[0], res[1], res[2], res[3], res[4], res[5], res[6], lam, False))

    return _aggregate_conformal_experts(y, H, qs, experts, pos, use_scale, temp=4.5)


# ----------------------------------------------------------- 2. ConformalAutoTheta kernels


@_njit(cache=True, error_model="numpy")
def _theta_ms_core_nb(y, m, sea_mode, theta, dynamic, alpha, phi, huber_k, H, use_scale):
    """Causal Fiorucci et al. (2016) STM/OTM/DSTM/DOTM + damped drift + seasonal decomp."""
    n = len(y)
    f_out = np.empty(H, dtype=np.float64)
    s_buf = np.zeros(max(m, 1), dtype=np.float64)

    k0 = min(n, max(m, 4))
    l0 = 0.0
    for i in range(k0):
        l0 += y[i]
    l0 /= max(k0, 1)

    if sea_mode == 1 and m > 1:
        k_cyc = 2 if n >= 2 * m else 1
        for j in range(m):
            acc = 0.0
            for c in range(k_cyc):
                acc += y[c * m + j]
            s_buf[j] = acc / k_cyc - l0
        sm = 0.0
        for j in range(m):
            sm += s_buf[j]
        sm /= m
        for j in range(m):
            s_buf[j] -= sm
    elif sea_mode == 2 and m > 1:
        l_safe = l0 if abs(l0) > 1e-8 else 1.0
        for j in range(m):
            val = (y[j] / l_safe) if j < n else 1.0
            if val < 0.1 or val > 10.0 or not np.isfinite(val):
                val = 1.0
            s_buf[j] = val
        sm = 0.0
        for j in range(m):
            sm += s_buf[j]
        sm = sm / m if sm > 1e-8 else 1.0
        for j in range(m):
            s_buf[j] /= sm
    else:
        for j in range(len(s_buf)):
            s_buf[j] = 1.0 if sea_mode == 2 else 0.0

    phi_h = np.empty(max(H, 1), dtype=np.float64)
    acc_p = 0.0
    pw = 1.0
    for k in range(max(H, 1)):
        acc_p += pw
        phi_h[k] = acc_p
        pw *= phi

    l_ses = l0
    sum_x = 0.0
    sum_y = 0.0
    sum_xy = 0.0
    sum_xx = 0.0
    B_t = 0.0
    gamma_s = 0.08

    d0 = 0.0
    for i in range(1, min(n, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(min(n, 30) - 1, 1), 1e-4)
    run_ad = 0.0
    nz_sum = 0.0
    nz_cnt = 0

    t_warm = max(2 * m, 14) if m > 1 else 10
    n_orig = max(0, n - H - t_warm)
    max_orig = min(n_orig, 365)
    t_rec_start = n - H - max_orig

    z_mat = np.empty((max(max_orig, 1), max(H, 1)), dtype=np.float64)
    f_mat = np.empty((max(max_orig, 1), max(H, 1)), dtype=np.float64)
    sc_hist = np.empty(max(max_orig, 1), dtype=np.float64)
    loss_1 = 0.0
    rec_i = 0

    drift_w = 1.0 - (1.0 / theta)
    one_m_a = 1.0 - alpha
    pow_a = 1.0

    for t in range(n):
        idx = t % m if m > 1 else 0
        s_t = s_buf[idx]

        run_mad = (run_ad / t) if t > 0 else sc_e
        nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
        sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
        sc_huber = sc_e if sc_e > sc_floor else sc_floor
        sc_cur = sc_huber if use_scale else 1.0

        if H > 0 and max_orig > 0 and t >= t_rec_start and t < n - H and rec_i < max_orig:
            sc_hist[rec_i] = sc_cur
            base_lag = (1.0 - pow_a) / max(alpha, 1e-4)
            for k in range(H):
                fk_des = l_ses + drift_w * B_t * (base_lag + (phi_h[k] - 1.0))
                sk = s_buf[(t + k) % m] if m > 1 else (1.0 if sea_mode == 2 else 0.0)
                fk = fk_des if sea_mode == 0 else (fk_des + sk if sea_mode == 1 else fk_des * sk)
                f_mat[rec_i, k] = fk
                z_mat[rec_i, k] = (y[t + k] - fk) / sc_cur
            rec_i += 1

        base_lag = (1.0 - pow_a) / max(alpha, 1e-4)
        mu_des = l_ses + drift_w * B_t * base_lag
        mu = mu_des if sea_mode == 0 else (mu_des + s_t if sea_mode == 1 else mu_des * s_t)
        if not np.isfinite(mu) or abs(mu) > 1e14:
            return f_out, z_mat, f_mat, sc_hist, 0, sc_cur, 1e30, False

        e = y[t] - mu
        if t >= t_warm:
            loss_1 += e * e

        e_st = e
        if huber_k > 0.0:
            cap = huber_k * sc_huber
            if e_st > cap:
                e_st = cap
            elif e_st < -cap:
                e_st = -cap

        sc_e = max(0.10 * min(abs(e), 4.0 * sc_huber) + 0.90 * sc_e, sc_floor)
        if t > 0:
            run_ad += abs(y[t] - y[t - 1])
        if abs(y[t]) > 0.0:
            nz_sum += abs(y[t])
            nz_cnt += 1

        y_rob = mu + e_st
        if sea_mode == 0:
            y_des = y_rob
        elif sea_mode == 1:
            y_des = y_rob - s_t
            s_buf[idx] = s_t + gamma_s * e_st
        else:
            s_den = s_t if abs(s_t) > 1e-4 else 1e-4
            y_des = y_rob / s_den
            l_den = mu_des if abs(mu_des) > 1e-4 else 1e-4
            s_buf[idx] = min(15.0, max(0.08, s_t + gamma_s * (e_st / l_den)))
            if m > 1 and idx == m - 1:
                sm = 0.0
                for j in range(m):
                    sm += s_buf[j]
                sm /= m
                if 0.1 < sm < 10.0:
                    for j in range(m):
                        s_buf[j] /= sm

        if t == 0:
            l_ses = y_des
        else:
            l_ses = alpha * y_des + one_m_a * (l_ses + drift_w * B_t)
        pow_a *= one_m_a

        x_t = float(t)
        sum_x += x_t
        sum_y += y_des
        sum_xy += x_t * y_des
        sum_xx += x_t * x_t
        if t >= 3 and (dynamic or t <= t_warm):
            nt = float(t + 1)
            denom = nt * sum_xx - sum_x * sum_x
            if denom > 1e-9:
                B_new = (nt * sum_xy - sum_x * sum_y) / denom
                if np.isfinite(B_new):
                    B_t = B_new

    run_mad = (run_ad / n) if n > 0 else sc_e
    nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
    sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
    sc_last = (sc_e if sc_e > sc_floor else sc_floor) if use_scale else 1.0

    base_lag = (1.0 - pow_a) / max(alpha, 1e-4)
    for k in range(H):
        fk_des = l_ses + drift_w * B_t * (base_lag + (phi_h[k] - 1.0))
        sk = s_buf[(n + k) % m] if m > 1 else (1.0 if sea_mode == 2 else 0.0)
        f_out[k] = fk_des if sea_mode == 0 else (fk_des + sk if sea_mode == 1 else fk_des * sk)

    return f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, loss_1, True


@_njit(cache=True, error_model="numpy")
def _fit_fast_theta_ms_nb(y, m, sea_mode, dynamic, phi, huber_k, H, use_scale):
    a_grid = np.array([0.05, 0.15, 0.35, 0.65])
    th_grid = np.array([1.25, 2.0, 3.5])
    best_l = 1e30
    ba = 0.2
    bth = 2.0
    found = False
    for ia in range(len(a_grid)):
        for it in range(len(th_grid)):
            _, _, _, _, _, _, lv, ok = _theta_ms_core_nb(
                y, m, sea_mode, th_grid[it], dynamic, a_grid[ia], phi, huber_k, 0, use_scale
            )
            if ok and lv < best_l:
                best_l = lv
                ba = a_grid[ia]
                bth = th_grid[it]
                found = True
    if not found:
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 1e30, False
    return _theta_ms_core_nb(y, m, sea_mode, bth, dynamic, ba, phi, huber_k, H, use_scale)


def _run_autotheta_quantiles(y_raw: np.ndarray, H: int, m: int, qs: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    y = y_raw[-max_len:] if len(y_raw) > max_len else y_raw
    n = len(y)
    if n < max(16, H + 8):
        mu = float(np.mean(y[-min(n, 14) :]))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu), np.tile(q, (H, 1))

    pos = float(np.min(y)) >= 0.0
    strict_pos = float(np.min(y)) > 0.0
    use_scale = float(np.mean(y <= 0.0)) < 0.15

    specs: list[tuple[int, bool, float, float, float]] = [
        (0, True, 1.00, 0.0, 1.0),
        (0, True, 0.90, 0.0, 1.0),
    ]
    if m > 1 and n >= 2 * m + H + 8:
        specs.extend([
            (1, False, 1.00, 0.0, 1.0),
            (1, True, 1.00, 0.0, 1.0),
            (1, True, 0.90, 0.0, 1.0),
            (1, True, 0.90, 4.5, 1.0),
        ])
        if strict_pos:
            specs.extend([
                (2, True, 1.00, 0.0, 1.0),
                (2, True, 0.90, 0.0, 1.0),
                (1, True, 1.00, 0.0, 0.0),
                (1, True, 0.90, 0.0, 0.0),
            ])
    elif strict_pos:
        specs.append((0, True, 0.90, 0.0, 0.0))

    experts: list[tuple] = []
    for sea_mode, dyn, phi, hk, lam in specs:
        yw = _boxcox_fwd_nb(y, lam)
        f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, _, ok = _fit_fast_theta_ms_nb(
            yw, m if sea_mode > 0 else 1, sea_mode, dyn, phi, hk, H, use_scale
        )
        if ok and n_rec >= 16:
            t_rec_start = n - H - n_rec
            experts.append((f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, t_rec_start, lam, False))
    pt, Q = _aggregate_conformal_experts(y, H, qs, experts, pos, use_scale, temp=4.0)
    if pos and not use_scale:
        p_h, q_h = _fit_intermittent_family(y, H, m, qs, "croston_sba", True, max_len)
        pt = 0.5 * pt + 0.5 * p_h
        Q = np.sort(0.5 * Q + 0.5 * q_h, axis=1)
    return pt, Q


# ----------------------------------------------------------- 3. ConformalAutoMFLES kernels


def _mfles_fit_predict_py(y, periods, K_arr, trend_mode, ridge_lam, ses_alpha, H):
    n = len(y)
    n_tr = 0 if trend_mode == 0 else (1 if trend_mode == 1 else 2)
    knot = float(int(0.65 * n))
    scale_t = float(max(n, 1))
    t_arr = np.arange(n, dtype=np.float64)
    cols = [np.ones(n, dtype=np.float64)]
    if n_tr >= 1:
        cols.append(t_arr / scale_t)
    if n_tr >= 2:
        cols.append(np.maximum(0.0, t_arr - knot) / scale_t)
    for s in range(len(periods)):
        ms = float(periods[s])
        ks = int(K_arr[s])
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                ang = (2.0 * math.pi * j / ms) * t_arr
                cols.append(np.sin(ang))
                cols.append(np.cos(ang))
    X = np.column_stack(cols)
    w = _solve_ridge_nb(X, y, ridge_lam)
    res = y - X @ w
    mad = max(float(np.median(np.abs(res))) * 1.4826, 1e-6)
    cap = 3.0 * mad
    dw = _solve_ridge_nb(X, np.clip(res, -cap, cap), ridge_lam * 2.0)
    w = w + 0.65 * dw
    res = y - X @ w
    l_r = float(res[0])
    for t in range(1, n):
        rc = float(res[t])
        if rc > cap:
            rc = cap
        elif rc < -cap:
            rc = -cap
        l_r = ses_alpha * rc + (1.0 - ses_alpha) * l_r
    dev = res - l_r
    num = float(np.dot(dev[1:], dev[:-1]))
    den = float(np.dot(dev[:-1], dev[:-1])) + 1e-6
    rho = max(-0.75, min(0.75, num / den))
    last_dev = float(dev[-1])
    phi_tr = 0.92 if n_tr >= 2 else 0.96
    steps = np.cumsum(phi_tr ** np.arange(H, dtype=np.float64))
    t_eff = (n - 1.0) + steps
    tk = n + np.arange(H, dtype=np.float64)
    f_cols = [np.ones(H, dtype=np.float64)]
    if n_tr >= 1:
        f_cols.append(t_eff / scale_t)
    if n_tr >= 2:
        f_cols.append(np.maximum(0.0, t_eff - knot) / scale_t)
    for s in range(len(periods)):
        ms = float(periods[s])
        ks = int(K_arr[s])
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                ang = (2.0 * math.pi * j / ms) * tk
                f_cols.append(np.sin(ang))
                f_cols.append(np.cos(ang))
    X_f = np.column_stack(f_cols)
    return X_f @ w + l_r + (rho ** np.arange(1, H + 1, dtype=np.float64)) * last_dev


if _HAS_NUMBA:

    @_njit(cache=True, error_model="numpy")
    def _mfles_fit_predict_nb(y, periods, K_arr, trend_mode, ridge_lam, ses_alpha, H):
        """Stagewise boosted MFLES (trend + multi-seasonal Fourier + Huber boost + SES/AR(1))."""
        n = len(y)
        n_tr = 0 if trend_mode == 0 else (1 if trend_mode == 1 else 2)
        n_fou = 0
        for s in range(len(periods)):
            if periods[s] >= 2 and K_arr[s] > 0:
                n_fou += 2 * K_arr[s]
        p = 1 + n_tr + n_fou

        knot = float(int(0.65 * n))
        scale_t = float(max(n, 1))

        X = np.empty((n, p), dtype=np.float64)
        for t in range(n):
            col = 0
            X[t, col] = 1.0
            col += 1
            tf = float(t) / scale_t
            if n_tr >= 1:
                X[t, col] = tf
                col += 1
            if n_tr >= 2:
                X[t, col] = (float(t) - knot) / scale_t if float(t) > knot else 0.0
                col += 1
            for s in range(len(periods)):
                ms = float(periods[s])
                ks = K_arr[s]
                if ms >= 2.0 and ks > 0:
                    for j in range(1, ks + 1):
                        ang = 2.0 * math.pi * float(j) * float(t) / ms
                        X[t, col] = math.sin(ang)
                        col += 1
                        X[t, col] = math.cos(ang)
                        col += 1

        w = _solve_ridge_nb(X, y, ridge_lam)
        res = np.empty(n, dtype=np.float64)
        abs_res = np.empty(n, dtype=np.float64)
        for t in range(n):
            s_val = 0.0
            for c in range(p):
                s_val += X[t, c] * w[c]
            r = y[t] - s_val
            res[t] = r
            abs_res[t] = abs(r)

        abs_res.sort()
        mad = max(abs_res[n // 2] * 1.4826, 1e-6)
        res_clip = np.empty(n, dtype=np.float64)
        cap = 3.0 * mad
        for t in range(n):
            r = res[t]
            if r > cap:
                r = cap
            elif r < -cap:
                r = -cap
            res_clip[t] = r

        dw = _solve_ridge_nb(X, res_clip, ridge_lam * 2.0)
        for c in range(p):
            w[c] += 0.65 * dw[c]

        for t in range(n):
            s_val = 0.0
            for c in range(p):
                s_val += X[t, c] * w[c]
            res[t] = y[t] - s_val

        l_r = res[0]
        num = 0.0
        den = 1e-9
        for t in range(1, n):
            r_prev = res[t - 1]
            r_cur = res[t]
            if abs(r_cur) > cap:
                r_cur = cap if r_cur > 0.0 else -cap
            l_r = ses_alpha * r_cur + (1.0 - ses_alpha) * l_r
            num += (res[t] - l_r) * (r_prev - l_r)
            den += (r_prev - l_r) * (r_prev - l_r)
        rho = max(-0.75, min(0.75, num / (den + 1e-6)))
        last_dev = res[n - 1] - l_r

        f_out = np.empty(H, dtype=np.float64)
        phi_tr = 0.92 if n_tr >= 2 else 0.96
        t_eff = float(n - 1)
        step_d = 1.0
        rho_k = rho
        for k in range(H):
            t_eff += step_d
            step_d *= phi_tr
            tk_actual = float(n + k)
            val = w[0]
            col = 1
            if n_tr >= 1:
                val += w[col] * (t_eff / scale_t)
                col += 1
            if n_tr >= 2:
                val += w[col] * ((t_eff - knot) / scale_t if t_eff > knot else 0.0)
                col += 1
            for s in range(len(periods)):
                ms = float(periods[s])
                ks = K_arr[s]
                if ms >= 2.0 and ks > 0:
                    for j in range(1, ks + 1):
                        ang = 2.0 * math.pi * float(j) * tk_actual / ms
                        val += w[col] * math.sin(ang)
                        col += 1
                        val += w[col] * math.cos(ang)
                        col += 1
            val += l_r + rho_k * last_dev
            rho_k *= rho
            f_out[k] = val
        return f_out

else:
    _mfles_fit_predict_nb = _mfles_fit_predict_py


@_njit(cache=True, error_model="numpy")
def _mfles_backtest_ms_nb(y, periods, K_arr, trend_mode, ridge_lam, ses_alpha, H, use_scale):
    n = len(y)
    max_m = 1
    for i in range(len(periods)):
        if periods[i] > max_m:
            max_m = periods[i]
    t_warm = max(2 * max_m, 24)
    if n - H - t_warm < 16:
        t_warm = max(16, n // 3)
    n_avail = n - H - t_warm
    if n_avail < 12:
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, np.zeros(1, dtype=np.int64), False

    target_orig = 48
    stride = max(1, n_avail // target_orig)
    n_orig = min(target_orig, n_avail)
    t_starts = np.empty(n_orig, dtype=np.int64)
    for i in range(n_orig):
        t_starts[n_orig - 1 - i] = (n - H - 1) - i * stride
    valid_cnt = 0
    for i in range(n_orig):
        if t_starts[i] >= t_warm:
            valid_cnt += 1
    if valid_cnt < 12:
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, np.zeros(1, dtype=np.int64), False

    z_mat = np.empty((valid_cnt, H), dtype=np.float64)
    f_mat = np.empty((valid_cnt, H), dtype=np.float64)
    sc_hist = np.empty(valid_cnt, dtype=np.float64)
    orig_idx = np.empty(valid_cnt, dtype=np.int64)

    ri = 0
    for i in range(n_orig):
        t0 = t_starts[i]
        if t0 < t_warm:
            continue
        y_sub = y[:t0]
        if use_scale:
            ad = 0.0
            nz_s = 0.0
            nz_c = 0
            for j in range(1, t0):
                ad += abs(y_sub[j] - y_sub[j - 1])
            for j in range(t0):
                if abs(y_sub[j]) > 0.0:
                    nz_s += abs(y_sub[j])
                    nz_c += 1
            rmad = ad / max(t0 - 1, 1)
            nzm = (nz_s / nz_c) if nz_c > 0 else 1.0
            st_r = max(1, t0 - 30)
            rad = 0.0
            for j in range(st_r, t0):
                rad += abs(y_sub[j] - y_sub[j - 1])
            loc_mad = rad / max(t0 - st_r, 1)
            sc_cur = max(loc_mad, 0.35 * rmad, 0.10 * nzm, 1e-3)
        else:
            sc_cur = 1.0
        fk = _mfles_fit_predict_nb(y_sub, periods, K_arr, trend_mode, ridge_lam, ses_alpha, H)
        sc_hist[ri] = sc_cur
        orig_idx[ri] = t0
        for k in range(H):
            f_mat[ri, k] = fk[k]
            z_mat[ri, k] = (y[t0 + k] - fk[k]) / sc_cur
        ri += 1

    if use_scale:
        ad = 0.0
        nz_s = 0.0
        nz_c = 0
        for j in range(1, n):
            ad += abs(y[j] - y[j - 1])
        for j in range(n):
            if abs(y[j]) > 0.0:
                nz_s += abs(y[j])
                nz_c += 1
        rmad = ad / max(n - 1, 1)
        nzm = (nz_s / nz_c) if nz_c > 0 else 1.0
        st_r = max(1, n - 30)
        rad = 0.0
        for j in range(st_r, n):
            rad += abs(y[j] - y[j - 1])
        loc_mad = rad / max(n - st_r, 1)
        sc_last = max(loc_mad, 0.35 * rmad, 0.10 * nzm, 1e-3)
    else:
        sc_last = 1.0

    f_out = _mfles_fit_predict_nb(y, periods, K_arr, trend_mode, ridge_lam, ses_alpha, H)
    return f_out, z_mat, f_mat, sc_hist, ri, sc_last, orig_idx, True


def _normalize_periods(season_length: int | Sequence[int] | None) -> np.ndarray:
    if season_length is None:
        return np.array([1], dtype=np.int64)
    if isinstance(season_length, (int, np.integer)):
        p = int(season_length)
        return np.array([p if p >= 2 else 1], dtype=np.int64)
    vals = [int(x) for x in season_length if int(x) >= 2]
    return np.array(vals if vals else [1], dtype=np.int64)


def _run_automfles_quantiles(
    y_raw: np.ndarray,
    H: int,
    periods: np.ndarray,
    qs: np.ndarray,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    y = y_raw[-max_len:] if len(y_raw) > max_len else y_raw
    n = len(y)
    if n < max(20, H + 12):
        mu = float(np.mean(y[-min(n, 14) :]))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu), np.tile(q, (H, 1))

    pos = float(np.min(y)) >= 0.0
    strict_pos = float(np.min(y)) > 0.0
    use_scale = float(np.mean(y <= 0.0)) < 0.15

    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in periods], dtype=np.int64)
    k_hi = np.array([min(6, int(p) // 2) if int(p) >= 2 else 0 for p in periods], dtype=np.int64)

    configs: list[tuple[np.ndarray, int, float, float, float]] = [
        (k_lo, 0, 1.0, 0.15, 1.0),
        (k_lo, 1, 1.0, 0.15, 1.0),
        (k_lo, 2, 1.5, 0.20, 1.0),
        (k_hi, 2, 2.0, 0.12, 1.0),
        (k_lo, 1, 1.0, 0.55, 1.0),
    ]
    if strict_pos:
        configs.extend([
            (k_lo, 1, 1.0, 0.15, 0.0),
            (k_lo, 2, 1.5, 0.20, 0.0),
            (k_hi, 2, 2.0, 0.12, 0.0),
            (k_lo, 1, 1.0, 0.55, 0.0),
        ])

    u = qs[None, :]
    med_idx = int(np.argmin(np.abs(qs - 0.5)))
    q_list: list[np.ndarray] = []
    pt_list: list[np.ndarray] = []
    pl_scores: list[float] = []
    rmse_scores: list[float] = []

    for K_arr, tr_m, rl, sa, lam in configs:
        yw = _boxcox_fwd_nb(y, lam)
        f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, orig_idx, ok = _mfles_backtest_ms_nb(
            yw, periods, K_arr, tr_m, rl, sa, H, use_scale
        )
        if not ok or n_rec < 12 or not np.all(np.isfinite(f_out)):
            continue
        qv_all = _col_quantiles_nb(z_mat, n_rec, qs)
        q_exp = f_out[:, None] + sc_last * qv_all
        if abs(lam - 1.0) > 1e-6:
            q_exp = _boxcox_inv_arr(q_exp, lam)
            pt_raw = _boxcox_inv_arr(f_out, lam)
        else:
            pt_raw = f_out.copy()
        if pos:
            q_exp = np.maximum(q_exp, 0.0)
            pt_raw = np.maximum(pt_raw, 0.0)
        q_exp = np.sort(q_exp, axis=1)
        pt_exp = pt_raw if not use_scale else (0.75 * pt_raw + 0.25 * q_exp[:, med_idx])

        cv_n = max(4, n_rec // 3)
        if n_rec - cv_n < 6:
            continue
        q_tr_all = _col_quantiles_nb(z_mat, n_rec - cv_n, qs)
        f_val = f_mat[n_rec - cv_n : n_rec]
        q_val = f_val[:, :, None] + sc_hist[n_rec - cv_n : n_rec, None, None] * q_tr_all[None, :, :]
        p_val = f_val
        if abs(lam - 1.0) > 1e-6:
            q_val = _boxcox_inv_arr(q_val, lam)
            p_val = _boxcox_inv_arr(p_val, lam)
        if pos:
            q_val = np.maximum(q_val, 0.0)
            p_val = np.maximum(p_val, 0.0)
        v_orig = orig_idx[n_rec - cv_n : n_rec]
        y_val = y[v_orig[:, None] + np.arange(H)[None, :]]
        d_val = y_val[:, :, None] - q_val
        cv_pl = float(np.mean(np.where(d_val >= 0.0, u[None, :, :] * d_val, (u[None, :, :] - 1.0) * d_val)))
        p_eval = p_val if not use_scale else (0.75 * p_val + 0.25 * q_val[:, :, med_idx])
        cv_rmse = float(np.sqrt(np.mean((y_val - p_eval) ** 2)))
        if np.isfinite(cv_pl) and np.isfinite(cv_rmse):
            q_list.append(q_exp)
            pt_list.append(pt_exp)
            pl_scores.append(cv_pl)
            rmse_scores.append(cv_rmse)

    if not q_list:
        mu = float(np.mean(y[-min(n, 28) :]))
        q = _vec_quantiles_nb(y[-min(n, 180) :], qs)
        return np.full(H, mu), np.tile(q, (H, 1))

    sp = np.asarray(pl_scores, dtype=np.float64)
    sp_min = max(float(np.min(sp)), 1e-9)
    wp = np.exp(-4.5 * np.minimum(5.0, (sp - sp_min) / sp_min))
    wp /= wp.sum()

    sr = np.asarray(rmse_scores, dtype=np.float64)
    sr_min = max(float(np.min(sr)), 1e-9)
    wr = np.exp(-4.5 * np.minimum(5.0, (sr - sr_min) / sr_min))
    wr /= wr.sum()

    Q_agg = np.tensordot(wp, np.stack(q_list, axis=0), axes=(0, 0))
    P_agg = np.tensordot(wr, np.stack(pt_list, axis=0), axes=(0, 0))
    return P_agg, np.sort(Q_agg, axis=1)


# ----------------------------------------------------------- 4. ConformalAutoTBATS kernels


@_njit(cache=True, error_model="numpy")
def _tbats_ms_core_nb(y, periods, K_arr, alpha, beta, phi, gamma_s, ar_phi, huber_k, H, use_scale):
    """Orthogonal innovation-form De Livera et al. (2011) Trigonometric TBATS state space."""
    n = len(y)
    f_out = np.empty(H, dtype=np.float64)

    n_harm = 0
    max_m = 1
    for i in range(len(periods)):
        if periods[i] >= 2 and K_arr[i] > 0:
            n_harm += K_arr[i]
            if periods[i] > max_m:
                max_m = periods[i]

    cos_w = np.empty(max(n_harm, 1), dtype=np.float64)
    sin_w = np.empty(max(n_harm, 1), dtype=np.float64)
    idx_h = 0
    for i in range(len(periods)):
        ms = float(periods[i])
        ks = K_arr[i]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                om = 2.0 * math.pi * float(j) / ms
                cos_w[idx_h] = math.cos(om)
                sin_w[idx_h] = math.sin(om)
                idx_h += 1

    n_init = min(n, max(3 * max_m, 28))
    p_init = 1 + 2 * n_harm
    X0 = np.empty((n_init, p_init), dtype=np.float64)
    for t in range(n_init):
        X0[t, 0] = 1.0
        for j in range(n_harm):
            ang = math.atan2(sin_w[j], cos_w[j]) * float(t)
            X0[t, 1 + 2 * j] = math.cos(ang)
            X0[t, 1 + 2 * j + 1] = math.sin(ang)
    w0 = _solve_ridge_nb(X0, y[:n_init], 1.0)
    l = w0[0]
    b = 0.0
    s_st = np.zeros(max(n_harm, 1), dtype=np.float64)
    s_star = np.zeros(max(n_harm, 1), dtype=np.float64)
    for j in range(n_harm):
        s_st[j] = w0[1 + 2 * j]
        s_star[j] = w0[1 + 2 * j + 1]

    phi_sum = np.empty(max(H, 1), dtype=np.float64)
    acc_p = 0.0
    pw = 1.0
    for k in range(max(H, 1)):
        pw *= phi
        acc_p += pw
        phi_sum[k] = acc_p

    cos_kw = np.empty((max(H, 1), max(n_harm, 1)), dtype=np.float64)
    sin_kw = np.empty((max(H, 1), max(n_harm, 1)), dtype=np.float64)
    for j in range(n_harm):
        ck = 1.0
        sk = 0.0
        cw = cos_w[j]
        sw = sin_w[j]
        for k in range(max(H, 1)):
            cos_kw[k, j] = ck
            sin_kw[k, j] = sk
            nc = ck * cw - sk * sw
            ns = ck * sw + sk * cw
            ck = nc
            sk = ns

    d0 = 0.0
    for i in range(1, min(n, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_e = max(d0 / max(min(n, 30) - 1, 1), 1e-4)
    run_ad = 0.0
    nz_sum = 0.0
    nz_cnt = 0

    t_warm = max(2 * max_m, 20)
    if n - H - t_warm < 16:
        t_warm = max(12, n // 4)
    n_orig = max(0, n - H - t_warm)
    max_orig = min(n_orig, 300)
    t_rec_start = n - H - max_orig

    z_mat = np.empty((max(max_orig, 1), max(H, 1)), dtype=np.float64)
    f_mat = np.empty((max(max_orig, 1), max(H, 1)), dtype=np.float64)
    sc_hist = np.empty(max(max_orig, 1), dtype=np.float64)
    loss_1 = 0.0
    rec_i = 0
    d_err = 0.0
    g_eff = gamma_s / max(float(n_harm), 1.0)

    for t in range(n):
        run_mad = (run_ad / t) if t > 0 else sc_e
        nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
        sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
        sc_huber = sc_e if sc_e > sc_floor else sc_floor
        sc_cur = sc_huber if use_scale else 1.0

        if H > 0 and max_orig > 0 and t >= t_rec_start and t < n - H and rec_i < max_orig:
            sc_hist[rec_i] = sc_cur
            ar_pow = ar_phi
            for k in range(H):
                fk = l + (phi_sum[k] * b if beta > 0.0 else 0.0) + ar_pow * d_err
                for j in range(n_harm):
                    fk += s_st[j] * cos_kw[k, j] + s_star[j] * sin_kw[k, j]
                ar_pow *= ar_phi
                f_mat[rec_i, k] = fk
                z_mat[rec_i, k] = (y[t + k] - fk) / sc_cur
            rec_i += 1

        lt = l + (phi * b if beta > 0.0 else 0.0)
        s_sum = 0.0
        for j in range(n_harm):
            s_sum += s_st[j]
        mu = lt + s_sum + ar_phi * d_err
        if not np.isfinite(mu) or abs(mu) > 1e14:
            return f_out, z_mat, f_mat, sc_hist, 0, sc_cur, 1e30, False

        e = y[t] - mu
        if t >= t_warm:
            loss_1 += e * e

        e_st = e
        hk_eff = huber_k if huber_k > 0.0 else 6.0
        cap = hk_eff * sc_huber
        if e_st > cap:
            e_st = cap
        elif e_st < -cap:
            e_st = -cap

        sc_e = max(0.10 * min(abs(e), 4.0 * sc_huber) + 0.90 * sc_e, sc_floor)
        if t > 0:
            run_ad += abs(y[t] - y[t - 1])
        if abs(y[t]) > 0.0:
            nz_sum += abs(y[t])
            nz_cnt += 1

        l = lt + alpha * e_st
        if beta > 0.0:
            b = phi * b + beta * e_st
        d_err = ar_phi * d_err + (1.0 - alpha) * e_st

        for j in range(n_harm):
            sj = s_st[j] + g_eff * e_st
            sj_s = s_star[j]
            cw = cos_w[j]
            sw = sin_w[j]
            s_st[j] = sj * cw + sj_s * sw
            s_star[j] = -sj * sw + sj_s * cw

    run_mad = (run_ad / n) if n > 0 else sc_e
    nz_mean = (nz_sum / nz_cnt) if nz_cnt > 0 else 1.0
    sc_floor = max(0.35 * run_mad, 0.10 * nz_mean, 1e-3)
    sc_last = (sc_e if sc_e > sc_floor else sc_floor) if use_scale else 1.0

    ar_pow = ar_phi
    for k in range(H):
        fk = l + (phi_sum[k] * b if beta > 0.0 else 0.0) + ar_pow * d_err
        for j in range(n_harm):
            fk += s_st[j] * cos_kw[k, j] + s_star[j] * sin_kw[k, j]
        ar_pow *= ar_phi
        f_out[k] = fk

    return f_out, z_mat, f_mat, sc_hist, rec_i, sc_last, loss_1, True


@_njit(cache=True, error_model="numpy")
def _fit_fast_tbats_ms_nb(y, periods, K_arr, use_trend, use_ar, huber_k, H, use_scale):
    a_grid = np.array([0.04, 0.12, 0.30, 0.55])
    b_grid = np.array([0.01, 0.05]) if use_trend else np.array([0.0])
    p_grid = np.array([0.88, 0.96]) if use_trend else np.array([1.0])
    g_grid = np.array([0.04, 0.14]) if len(periods) > 0 and periods[0] >= 2 else np.array([0.0])
    ar_grid = np.array([0.0, 0.30, 0.60]) if use_ar else np.array([0.0])

    best_l = 1e30
    ba = 0.12
    bb = 0.0
    bp = 1.0
    bg = 0.04
    bar = 0.0
    found = False
    for ia in range(len(a_grid)):
        a = a_grid[ia]
        for ib in range(len(b_grid)):
            b = b_grid[ib]
            if b > a and use_trend:
                continue
            for ip in range(len(p_grid)):
                p = p_grid[ip]
                for ig in range(len(g_grid)):
                    g = g_grid[ig]
                    for iar in range(len(ar_grid)):
                        ar = ar_grid[iar]
                        _, _, _, _, _, _, lv, ok = _tbats_ms_core_nb(
                            y, periods, K_arr, a, b, p, g, ar, huber_k, 0, use_scale
                        )
                        if ok and lv < best_l:
                            best_l = lv
                            ba, bb, bp, bg, bar = a, b, p, g, ar
                            found = True
    if not found:
        return np.zeros(H), np.zeros((1, H)), np.zeros((1, H)), np.ones(1), 0, 1.0, 1e30, False
    return _tbats_ms_core_nb(y, periods, K_arr, ba, bb, bp, bg, bar, huber_k, H, use_scale)


def _run_autotbats_quantiles(
    y_raw: np.ndarray,
    H: int,
    periods: np.ndarray,
    qs: np.ndarray,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    y = y_raw[-max_len:] if len(y_raw) > max_len else y_raw
    n = len(y)
    if n < max(20, H + 12):
        mu = float(np.mean(y[-min(n, 14) :]))
        q = _vec_quantiles_nb(y, qs)
        return np.full(H, mu), np.tile(q, (H, 1))

    pos = float(np.min(y)) >= 0.0
    strict_pos = float(np.min(y)) > 0.0
    use_scale = float(np.mean(y <= 0.0)) < 0.15

    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in periods], dtype=np.int64)
    k_hi = np.array([min(6, int(p) // 2) if int(p) >= 2 else 0 for p in periods], dtype=np.int64)

    specs: list[tuple[np.ndarray, bool, bool, float, float]] = [
        (k_lo, False, True, 0.0, 1.0),
        (k_lo, True, True, 0.0, 1.0),
        (k_hi, True, True, 4.0, 1.0),
    ]
    if strict_pos:
        specs.extend([
            (k_lo, False, True, 0.0, 0.0),
            (k_lo, True, True, 0.0, 0.0),
            (k_lo, True, True, 4.0, 0.0),
            (k_lo, True, True, 0.0, 0.5),
        ])

    experts: list[tuple] = []
    for K_arr, u_tr, u_ar, hk, lam in specs:
        yw = _boxcox_fwd_nb(y, lam)
        f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, _, ok = _fit_fast_tbats_ms_nb(
            yw, periods, K_arr, u_tr, u_ar, hk, H, use_scale
        )
        if ok and n_rec >= 16:
            t_rec_start = n - H - n_rec
            experts.append((f_out, z_mat, f_mat, sc_hist, n_rec, sc_last, t_rec_start, lam, False))
    pt, Q = _aggregate_conformal_experts(y, H, qs, experts, pos, use_scale, temp=4.5)
    if pos and not use_scale:
        m_main = int(periods[0]) if len(periods) > 0 else 1
        p_h, q_h = _fit_intermittent_family(y, H, m_main, qs, "imapa", True, max_len)
        pt = 0.5 * pt + 0.5 * p_h
        Q = np.sort(0.5 * Q + 0.5 * q_h, axis=1)
    return pt, Q


# ----------------------------------------------------------- Shared _ConformalAutoBase


class _ConformalAutoBase(_Univariate):
    """Shared streaming + multi-step conformal driver for the Auto* family."""

    def __init__(
        self,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
    ):
        super().__init__(alpha=alpha)
        self.max_history = int(max_history)
        self.nonnegative = bool(nonnegative)
        self._fitted = False
        self._history: list[float] = []
        self._X_history: np.ndarray | None = None

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> "_ConformalAutoBase":
        arr = _series(y, "y")
        self._history = arr.tolist()
        if X is not None:
            Xm = np.asarray(X, dtype=np.float64)
            if Xm.ndim == 1:
                Xm = Xm[:, None]
            if Xm.shape[0] != len(arr) or not np.all(np.isfinite(Xm)):
                raise ValueError("X must have the same number of rows as y and contain only finite values.")
            self._X_history = Xm.copy()
        else:
            self._X_history = None
        self._fitted = True
        return self

    def _apply_exog_wrapper(
        self,
        y_arr: np.ndarray,
        h_int: int,
        qs_sorted: np.ndarray,
        X_future: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if X_future is None or self._X_history is None or len(y_arr) < 60:
            return self._forecast_quantiles_impl(y_arr, h_int, qs_sorted)
        Xf = np.asarray(X_future, dtype=np.float64)
        if Xf.ndim == 1:
            Xf = Xf[:, None]
        if Xf.shape[0] != h_int or Xf.shape[1] != self._X_history.shape[1]:
            raise ValueError("X_future must have shape (h, X.shape[1]).")
        if not np.all(np.isfinite(Xf)):
            raise ValueError("X_future must contain only finite values.")

        y_w = y_arr[-self.max_history :] if len(y_arr) > self.max_history else y_arr
        X_w = self._X_history[-len(y_w) :]
        zero_frac = float(np.mean(y_w <= 0.0))
        strict_pos = float(np.min(y_w)) > 0.0
        if zero_frac >= 0.15:
            return self._forecast_quantiles_impl(y_arr, h_int, qs_sorted)

        # Standardize X causally using training statistics
        mu_x = X_w.mean(axis=0)
        sd_x = np.maximum(X_w.std(axis=0), 1e-6)
        Xs_tr = (X_w - mu_x) / sd_x
        Xs_fu = (Xf - mu_x) / sd_x
        p_x = Xs_tr.shape[1]
        A = Xs_tr.T @ Xs_tr + 25.0 * np.eye(p_x)

        if strict_pos:
            ly = np.log(np.maximum(y_w, 1.0))
            k_win = min(28, max(7, len(y_w) // 6))
            ma = np.convolve(ly, np.ones(k_win) / k_win, mode="same")
            half = k_win // 2
            ma[:half] = ly[:k_win].mean()
            ma[-half:] = ly[-k_win:].mean()
            w_x = np.linalg.solve(A, Xs_tr.T @ (ly - ma))
            adj_tr = np.clip(Xs_tr @ w_x, -0.45, 0.45)
            adj_fu = np.clip(Xs_fu @ w_x, -0.45, 0.45)
            pt, q_s = self._forecast_quantiles_impl(y_w / np.exp(adj_tr), h_int, qs_sorted)
            mult = np.exp(adj_fu)
            return pt * mult, q_s * mult[:, None]

        # Additive exogenous ridge de-calendarization for signed series
        k_win = min(28, max(7, len(y_w) // 6))
        ma = np.convolve(y_w, np.ones(k_win) / k_win, mode="same")
        half = k_win // 2
        ma[:half] = y_w[:k_win].mean()
        ma[-half:] = y_w[-k_win:].mean()
        w_x = np.linalg.solve(A, Xs_tr.T @ (y_w - ma))
        pt, q_s = self._forecast_quantiles_impl(y_w - Xs_tr @ w_x, h_int, qs_sorted)
        shift = Xs_fu @ w_x
        return pt + shift, q_s + shift[:, None]

    def update(self, values: np.ndarray | float) -> "_ConformalAutoBase":
        self._check()
        vals = _series(values, "values")
        self._history.extend(vals.tolist())
        return self

    def _learn(self, values: np.ndarray) -> None:
        self._history.extend(np.asarray(values, dtype=np.float64).ravel().tolist())

    def _alphas_to_quantiles(self, alphas: tuple[float, ...]) -> tuple[np.ndarray, list[tuple[int, int]], int]:
        q_set = {0.5}
        for a in alphas:
            q_set.add(round(0.5 * a, 10))
            q_set.add(round(1.0 - 0.5 * a, 10))
        qs = np.array(sorted(q_set), dtype=np.float64)
        pairs = []
        for a in alphas:
            lo_q = round(0.5 * a, 10)
            hi_q = round(1.0 - 0.5 * a, 10)
            lo_i = int(np.argmin(np.abs(qs - lo_q)))
            hi_i = int(np.argmin(np.abs(qs - hi_q)))
            pairs.append((lo_i, hi_i))
        med_i = int(np.argmin(np.abs(qs - 0.5)))
        return qs, pairs, med_i

    def forecast_quantiles(
        self,
        h: int,
        quantiles: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
        X_future: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(point, Q)`` of shapes ``(h,)`` and ``(h, len(quantiles))`` without mutating state."""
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
        pt, q_sorted = self._apply_exog_wrapper(y_arr, h_int, qs_sorted, X_future)
        if self.nonnegative:
            pt = np.maximum(pt, 0.0)
            q_sorted = np.maximum(q_sorted, 0.0)
        q_sorted = np.sort(q_sorted, axis=1)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return pt, q_sorted[:, inv]

    def forecast(
        self,
        h: int,
        alpha: float | Sequence[float] | None = None,
        level: Sequence[float] | None = None,
        X_future: np.ndarray | None = None,
    ) -> ForecastResult:
        """Non-mutating multi-step point + distribution-free conformal interval forecast."""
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
        qs, pairs, _ = self._alphas_to_quantiles(al)
        pt, Q = self.forecast_quantiles(h=h, quantiles=qs, X_future=X_future)
        h_int = int(h)
        iv = np.empty((h_int, 2, len(al)), dtype=np.float64)
        for j, (li, hi) in enumerate(pairs):
            iv[:, 0, j] = np.minimum(Q[:, li], pt)
            iv[:, 1, j] = np.maximum(Q[:, hi], pt)
        if single:
            return ForecastResult(predictions=pt, intervals=iv[:, :, 0], alphas=al)
        return ForecastResult(predictions=pt, intervals=iv, alphas=al)

    def predict(self) -> float:
        """One-step point forecast."""
        res = self.forecast(h=1, alpha=self.alpha)
        return float(res.predictions[0])

    def predict_interval(self, alpha: float | Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
        """One-step prediction interval(s) matching ``pyconformal`` convention."""
        al, single = _levels(alpha, self.alpha)
        res = self.forecast(h=1, alpha=al[0] if single else list(al))
        if single:
            return res.intervals[0]
        return res.intervals[0]

    def _forecast(self, prefix: np.ndarray, alphas: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One-step forecasts across a revealed batch prefix (strictly causal)."""
        k = len(prefix)
        A = len(alphas)
        lo = np.empty((k, A), dtype=np.float64)
        hi = np.empty((k, A), dtype=np.float64)
        pt = np.empty(k, dtype=np.float64)
        qs, pairs, _ = self._alphas_to_quantiles(alphas)
        base = np.asarray(self._history, dtype=np.float64)
        for j in range(k):
            y_cur = base if j == 0 else np.concatenate([base, prefix[:j]])
            p1, q1 = self._forecast_quantiles_impl(y_cur, 1, qs)
            if self.nonnegative:
                p1 = np.maximum(p1, 0.0)
                q1 = np.maximum(q1, 0.0)
            q1 = np.sort(q1, axis=1)
            pt[j] = float(p1[0])
            for a_i, (li, ui) in enumerate(pairs):
                lo[j, a_i] = min(float(q1[0, li]), pt[j])
                hi[j, a_i] = max(float(q1[0, ui]), pt[j])
        return lo, hi, pt

    def run(
        self,
        y: np.ndarray,
        alpha: float | Sequence[float] | None = None,
        batch_size: int = 1,
    ) -> UnivariateResult:
        """Replay a test stream strictly causally with batch updates."""
        self._check()
        yv = _series(y, "y")
        al, single = _levels(alpha, self.alpha)
        bs = max(1, int(batch_size))
        T = len(yv)
        A = len(al)
        iv = np.empty((T, 2, A), dtype=np.float64)
        pt = np.empty(T, dtype=np.float64)
        for st in range(0, T, bs):
            en = min(st + bs, T)
            batch = yv[st:en]
            lo, hi, p = self._forecast(batch, al)
            iv[st:en, 0, :] = lo
            iv[st:en, 1, :] = hi
            pt[st:en] = p
            self._learn(batch)
        return UnivariateResult(
            intervals=iv[:, :, 0] if single else iv,
            predictions=pt,
            alphas=al,
            y=yv,
        )


# ----------------------------------------------------------- Public Estimator Classes


class ConformalAutoARIMA(_ConformalAutoBase):
    """Fast, distribution-free conformal replacement for ``AutoARIMA``.

    Combines exact multiplicative CSS Box-Jenkins SARIMA candidates (including
    the Airline model, seasonal ARMA with/without drift, and Box-Cox log/sqrt
    transforms) with 2-pass iterative Hannan-Rissanen SARIMA models via
    original-scale causal multi-step CV Hedge aggregation and horizon-specific
    empirical conformal quantiles.

    Parameters
    ----------
    season_length : int, default 1
        Seasonal period (e.g., 7 for daily weekly seasonality, 12 for monthly).
        Alias ``seasonal_period`` is also accepted.
    alpha : float, default 0.1
        Default miscoverage rate (``0.1`` gives 90% prediction intervals).
    max_history : int, default 730
        Maximum trailing observations used for fitting and conformal calibration.
    nonnegative : bool, default False
        If True, clip forecasts and intervals at zero.
    """

    def __init__(
        self,
        season_length: int = 1,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
        seasonal_period: int | None = None,
    ):
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nonnegative)
        m = season_length if seasonal_period is None else seasonal_period
        self.season_length = max(1, int(m))

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _run_autoarima_quantiles(y, h, self.season_length, qs, self.max_history)


class ConformalAutoTheta(_ConformalAutoBase):
    """Fast, distribution-free conformal replacement for ``AutoTheta``.

    Combines the full Fiorucci et al. (2016) Dynamic Optimized Theta family
    (``STM``, ``OTM``, ``DSTM``, ``DOTM``) with damped drift, Huber-robust
    smoothing, and automatic additive, multiplicative, and log-additive
    seasonal decompositions via original-scale causal CV Hedge aggregation and
    horizon-specific conformal quantiles.

    Parameters
    ----------
    season_length : int, default 1
        Seasonal period (alias ``seasonal_period`` also accepted).
    alpha : float, default 0.1
        Default miscoverage rate.
    max_history : int, default 730
        Maximum trailing observations used for fitting and calibration.
    nonnegative : bool, default False
        If True, clip forecasts and intervals at zero.
    """

    def __init__(
        self,
        season_length: int = 1,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
        seasonal_period: int | None = None,
    ):
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nonnegative)
        m = season_length if seasonal_period is None else seasonal_period
        self.season_length = max(1, int(m))

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _run_autotheta_quantiles(y, h, self.season_length, qs, self.max_history)


class ConformalAutoMFLES(_ConformalAutoBase):
    """Fast, distribution-free conformal replacement for ``AutoMFLES``.

    Stagewise boosted decomposition combining piecewise-linear/flat/damped
    trends, single or multiple seasonal Fourier harmonics, Huber-reweighted
    residual boosting, and SES/AR(1) residual smoothing, evaluated across
    expanding-origin multi-step backtests for original-scale CV Hedge
    aggregation and exact horizon-specific conformal quantiles.

    Parameters
    ----------
    season_length : int or Sequence[int], default 1
        Single seasonal period (e.g., ``7``, ``12``) or multiple periods
        (e.g., ``[24, 168]`` for hourly daily + weekly seasonality).
        Alias ``seasonal_period`` is also accepted.
    alpha : float, default 0.1
        Default miscoverage rate.
    max_history : int, default 730
        Maximum trailing observations used for fitting and calibration.
    nonnegative : bool, default False
        If True, clip forecasts and intervals at zero.
    """

    def __init__(
        self,
        season_length: int | Sequence[int] = 1,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
        seasonal_period: int | Sequence[int] | None = None,
    ):
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nonnegative)
        m = season_length if seasonal_period is None else seasonal_period
        self.season_length = m
        self._periods = _normalize_periods(m)

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _run_automfles_quantiles(y, h, self._periods, qs, self.max_history)


class ConformalAutoTBATS(_ConformalAutoBase):
    """Fast, distribution-free conformal replacement for ``AutoTBATS``.

    Orthogonal innovation-form De Livera, Hyndman & Snyder (2011) TBATS state
    space combining single or multiple trigonometric Fourier seasonalities,
    automatic Box-Cox transformations (``lambda in {0, 0.5, 1}``), AR(1) error
    dynamics, and damped trend with analytical multi-step rollouts and
    horizon-specific conformal quantiles.

    Parameters
    ----------
    season_length : int or Sequence[int], default 1
        Single seasonal period (e.g., ``7``, ``12``) or multiple periods
        (e.g., ``[24, 168]``). Alias ``seasonal_period`` is also accepted.
    alpha : float, default 0.1
        Default miscoverage rate.
    max_history : int, default 730
        Maximum trailing observations used for fitting and calibration.
    nonnegative : bool, default False
        If True, clip forecasts and intervals at zero.
    """

    def __init__(
        self,
        season_length: int | Sequence[int] = 1,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
        seasonal_period: int | Sequence[int] | None = None,
    ):
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nonnegative)
        m = season_length if seasonal_period is None else seasonal_period
        self.season_length = m
        self._periods = _normalize_periods(m)

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _run_autotbats_quantiles(y, h, self._periods, qs, self.max_history)


class ConformalAutoForecast(_ConformalAutoBase):
    """Unified multi-family conformal forecaster (Syntetos-Boylan router + ensemble + exogenous X).

    Automatically profiles each series causally:
      * On intermittent non-negative series (``zero_frac >= 0.25``), routes to
        a fast Conformal Hurdle ensemble (CrostonSBA + IMAPA + TSB with GEB
        weekday-phase shrinkage).
      * On dense / smooth / seasonal / multi-seasonal series, combines four
        orthogonal conformal families (:class:`ConformalAutoTBATS`,
        :class:`ConformalAutoTheta`, :class:`ConformalAutoMFLES`, and
        :class:`ConformalAutoARIMA`) with Recency-Center + GEB-Stabilized Tails.
      * Accepts optional exogenous regressors ``X`` / ``X_future`` (e.g.,
        holidays, promotions, SNAP, prices) via ``fit(y, X=X)`` and
        ``forecast(h, X_future=X_future)``.
    """

    def __init__(
        self,
        season_length: int | Sequence[int] = 1,
        alpha: float = 0.1,
        max_history: int = 730,
        nonnegative: bool = False,
        seasonal_period: int | Sequence[int] | None = None,
    ):
        super().__init__(alpha=alpha, max_history=max_history, nonnegative=nonnegative)
        m = season_length if seasonal_period is None else seasonal_period
        self.season_length = m
        self._periods = _normalize_periods(m)
        self._m_main = int(self._periods[0]) if len(self._periods) > 0 else 1

    def _forecast_quantiles_impl(self, y: np.ndarray, h: int, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_w = y[-self.max_history :] if len(y) > self.max_history else y
        pos = float(np.min(y_w)) >= 0.0
        zero_frac = float(np.mean(y_w <= 0.0))
        if pos and zero_frac >= 0.25:
            p1, q1 = _fit_intermittent_family(y_w, h, self._m_main, qs, "croston_sba", True, self.max_history)
            p2, q2 = _fit_intermittent_family(y_w, h, self._m_main, qs, "imapa", True, self.max_history)
            p3, q3 = _fit_intermittent_family(y_w, h, self._m_main, qs, "tsb", True, self.max_history)
            return 0.40 * p1 + 0.35 * p2 + 0.25 * p3, np.sort(0.35 * q1 + 0.35 * q2 + 0.30 * q3, axis=1)

        p_tb, q_tb = _run_autotbats_quantiles(y_w, h, self._periods, qs, self.max_history)
        p_mf, q_mf = _run_automfles_quantiles(y_w, h, self._periods, qs, self.max_history)
        if len(self._periods) > 1:
            return 0.50 * p_tb + 0.50 * p_mf, np.sort(0.50 * q_tb + 0.50 * q_mf, axis=1)
        p_th, q_th = _run_autotheta_quantiles(y_w, h, self._m_main, qs, self.max_history)
        p_ar, q_ar = _run_autoarima_quantiles(y_w, h, self._m_main, qs, self.max_history)
        pt = 0.28 * p_tb + 0.28 * p_mf + 0.24 * p_th + 0.20 * p_ar
        Q = np.sort(0.28 * q_tb + 0.28 * q_mf + 0.24 * q_th + 0.20 * q_ar, axis=1)
        return pt, Q
