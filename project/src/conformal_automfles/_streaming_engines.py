"""Fast, strictly causal streaming conformal engines for ConformalAutoARIMA and ConformalAutoMFLES.

Pure NumPy with optional Numba JIT acceleration. Every expert produces strictly
causal 1-step-ahead out-of-sample residuals, standardized by causal local EWMA
volatility (or phase volatility), calibrated with finite-sample conformal
quantiles, and aggregated online via dual-scale pinball-loss Hedge with
MAD-winsorized quantiles, weighted-median blending, and zero-loss dominance gating.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._intermittent import _weighted_quantiles_nb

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



@_njit(cache=True, error_model="numpy")
def _phase_vol_loop_nb(eraw, m, flr, ph_sc_in):
    n = len(eraw)
    ph_sc = ph_sc_in.copy()
    z_all = np.empty(n, dtype=np.float64)
    s_all = np.empty(n + 1, dtype=np.float64)
    for t in range(n):
        ph = t % m
        sc = ph_sc[ph] if ph_sc[ph] > flr else flr
        s_all[t] = sc
        zv = eraw[t] / sc
        if zv > 20.0:
            zv = 20.0
        elif zv < -20.0:
            zv = -20.0
        z_all[t] = zv
        ae = abs(eraw[t])
        if ae > 4.0 * sc:
            ae = 4.0 * sc
        nv = 0.20 * ae + 0.80 * sc
        ph_sc[ph] = nv if nv > flr else flr
    return z_all, s_all


@_njit(cache=True, error_model="numpy")
def _vol_standardize(e_arr, lam, winsor_k, z_clip, floor):
    n = len(e_arr)
    z = np.empty(n, dtype=np.float64)
    s_arr = np.empty(n + 1, dtype=np.float64)
    k0 = min(n, 40)
    s0 = 0.0
    for i in range(k0):
        s0 += abs(e_arr[i])
    s = max(s0 / max(k0, 1), floor)
    s_arr[0] = s
    for i in range(n):
        sc = s if s > floor else floor
        v = min(z_clip, max(-z_clip, e_arr[i] / sc))
        z[i] = v
        ar = abs(e_arr[i])
        if winsor_k > 0.0 and ar > winsor_k * sc:
            ar = winsor_k * sc
        s = max(lam * ar + (1.0 - lam) * s, floor)
        s_arr[i + 1] = s
    return z, s_arr


@_njit(cache=True, error_model="numpy")
def _winsorize_2d_nb(Q_step, k_mad):
    nq, K, B = Q_step.shape
    out = Q_step.copy()
    if k_mad <= 0.0 or K < 3:
        return out
    buf = np.empty(K, dtype=np.float64)
    dev = np.empty(K, dtype=np.float64)
    for q in range(nq):
        for t in range(B):
            m = 0
            for k in range(K):
                v = Q_step[q, k, t]
                if np.isfinite(v):
                    buf[m] = v
                    m += 1
            if m < 3:
                continue
            arr = np.sort(buf[:m])
            mid = m // 2
            med = arr[mid] if (m & 1) else 0.5 * (arr[mid - 1] + arr[mid])
            for i in range(m):
                dev[i] = abs(arr[i] - med)
            darr = np.sort(dev[:m])
            sc = darr[mid] if (m & 1) else 0.5 * (darr[mid - 1] + darr[mid])
            if sc <= 0.0:
                p25 = 0.25 * (m - 1)
                i25 = int(p25)
                f25 = p25 - i25
                q25 = arr[i25] + f25 * (arr[min(i25 + 1, m - 1)] - arr[i25])
                p75 = 0.75 * (m - 1)
                i75 = int(p75)
                f75 = p75 - i75
                q75 = arr[i75] + f75 * (arr[min(i75 + 1, m - 1)] - arr[i75])
                sc = (q75 - q25) / 1.349
            if sc > 0.0 and np.isfinite(sc):
                lo_c = med - k_mad * sc
                hi_c = med + k_mad * sc
                for k in range(K):
                    v = Q_step[q, k, t]
                    if np.isfinite(v):
                        if v < lo_c:
                            out[q, k, t] = lo_c
                        elif v > hi_c:
                            out[q, k, t] = hi_c
    return out


@_njit(cache=True, error_model="numpy")
def _wmedian_rows_nb(Q_slice, W_slice):
    nq, K = Q_slice.shape
    out = np.empty(nq, dtype=np.float64)
    vals = np.empty(K, dtype=np.float64)
    wts = np.empty(K, dtype=np.float64)
    for q in range(nq):
        m = 0
        sw = 0.0
        for k in range(K):
            w = W_slice[q, k]
            v = Q_slice[q, k]
            if w > 0.0 and np.isfinite(w) and np.isfinite(v):
                vals[m] = v
                wts[m] = w
                sw += w
                m += 1
        if m == 0 or sw <= 0.0:
            out[q] = 0.0
            continue
        order = np.argsort(vals[:m])
        half = 0.5 * sw
        acc = 0.0
        res = vals[order[m - 1]]
        for i in range(m):
            idx = order[i]
            acc += wts[idx]
            if acc >= half:
                res = vals[idx]
                break
        out[q] = res
    return out


def _detect_season(h: np.ndarray, m_decl: int) -> int:
    n = len(h)
    if m_decl > 1 and n >= 2 * m_decl:
        return int(m_decl)
    if n < 36:
        return 1
    x = h[-min(n, 400):] - np.mean(h[-min(n, 400):])
    den = float(np.dot(x, x))
    if den <= 1e-12:
        return 1
    best_lag, best_acf = 1, 0.25
    for lag in (4, 7, 12, 24, 48, 52, 96, 168):
        if lag < len(x) // 2:
            ac = float(np.dot(x[:-lag], x[lag:]) / den)
            if ac > best_acf:
                best_acf, best_lag = ac, lag
    return best_lag


def _detect_super_season(h: np.ndarray, m_decl: int) -> int:
    n = len(h)
    if n < 48:
        return 1
    w = min(n, 1000)
    x = h[-w:] - np.mean(h[-w:])
    den = float(np.dot(x, x))
    if den <= 1e-12:
        return 1
    cands = ([int(m_decl) * 7, int(m_decl) * 4] if m_decl > 1 else []) + [7, 12, 24, 48, 52, 96, 144, 168]
    seen: set[int] = set()
    best_lag, best_acf = 1, 0.30
    for lag in cands:
        if lag <= 1 or lag in seen or lag > 168 or n < 2 * lag + 4 or lag >= len(x) // 2 + 1:
            continue
        seen.add(lag)
        ac = float(np.dot(x[:-lag], x[lag:]) / den)
        if ac > best_acf + 0.01 or (lag > best_lag and ac >= best_acf - 0.02 and ac > 0.45):
            best_acf, best_lag = ac, lag
    return best_lag


def _pinball(q: np.ndarray, y: float, tau: np.ndarray) -> np.ndarray:
    d = y - q
    return np.where(d >= 0.0, tau * d, (tau - 1.0) * d)


def _quick_cv_wis(
    yv: np.ndarray,
    l90: np.ndarray,
    h90: np.ndarray,
    l50: np.ndarray,
    h50: np.ndarray,
    pv: np.ndarray,
) -> float:
    w90 = (h90 - l90) + 20.0 * (np.maximum(l90 - yv, 0.0) + np.maximum(yv - h90, 0.0))
    w50 = (h50 - l50) + 4.0 * (np.maximum(l50 - yv, 0.0) + np.maximum(yv - h50, 0.0))
    return float(np.mean(0.5 * np.abs(yv - pv) + 0.05 * w90 + 0.25 * w50))


# ----------------------------------------------------------- Conformal Quantile Rules


def _conformal_quantiles(
    z: np.ndarray,
    q_lv: np.ndarray,
    rule: str = "interp",
    rho: float = 0.995,
    tail_blend: float = 4.0,
) -> np.ndarray:
    """Compute finite conformal quantiles on causal standardized residuals."""
    n = z.size
    if n == 0:
        return np.zeros(len(q_lv), dtype=np.float64)
    if rule == "interp":
        return np.quantile(z, q_lv)
    if rule == "split_exact_capped":
        zs = np.sort(z)
        out = np.empty(len(q_lv), dtype=np.float64)
        for i, tau in enumerate(q_lv):
            t = float(tau)
            if t > 0.5:
                k = int(math.ceil((n + 1) * t - 1e-12)) - 1
                out[i] = zs[min(n - 1, max(0, k))]
            elif t < 0.5:
                k = int(math.floor((n + 1) * t + 1e-12)) - 1
                out[i] = zs[min(n - 1, max(0, k))]
            else:
                out[i] = float(np.median(zs))
        return out
    if rule == "split_sym":
        med = float(np.median(z))
        az = np.sort(np.abs(z - med))
        out = np.empty(len(q_lv), dtype=np.float64)
        for i, tau in enumerate(q_lv):
            t = float(tau)
            if abs(t - 0.5) < 1e-9:
                out[i] = med
            else:
                cov_lv = abs(2.0 * t - 1.0)
                k = int(math.ceil((n + 1) * cov_lv - 1e-12)) - 1
                rad = az[min(n - 1, max(0, k))]
                out[i] = med + rad if t > 0.5 else med - rad
        return out
    if rule == "recency_geb":
        q_unw = np.quantile(z, q_lv)
        if n < 20:
            return q_unw
        w_rec = rho ** np.arange(n - 1, -1, -1, dtype=np.float64)
        q_rec = _weighted_quantiles_nb(z.astype(np.float64, copy=False), w_rec, q_lv.astype(np.float64, copy=False))
        tail_fac = 0.25 / np.maximum(q_lv * (1.0 - q_lv), 0.005)
        w_unw = np.clip((tail_blend * (tail_fac - 1.0)) / (10.0 + tail_blend * (tail_fac - 1.0)), 0.0, 0.95)
        return w_unw * q_unw + (1.0 - w_unw) * q_rec
    return np.quantile(z, q_lv)


# ----------------------------------------------------------- Numba ARIMA Kernels


@_njit(cache=True, error_model="numpy")
def _sarima_filter_1step_nb(y, m, d, D, phi1, th1, Th1, drift_alpha, huber_k):
    """Strictly causal 1-step SARIMA(1,d,1)(0,D,1)_m filter with optional adaptive EWMA drift."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
    eps = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    off = d + D * (m if m > 1 else 0)

    for t in range(n):
        if t < off:
            z[t] = 0.0
        elif d == 1 and D == 0:
            z[t] = y[t] - y[t - 1]
        elif d == 0 and D == 1 and m > 1:
            z[t] = y[t] - y[t - m]
        elif d == 1 and D == 1 and m > 1:
            z[t] = y[t] - y[t - 1] - y[t - m] + y[t - m - 1]
        else:
            z[t] = y[t]

    d0 = 0.0
    c_d = min(n, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(c_d - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    drift_ewma = 0.0
    st = max(off + 1, 1)
    loss = 0.0
    loss_n = 0
    t_warm = max(off + (m if D > 0 and m > 1 else 2), 6)

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        zp = drift_ewma * (1.0 - phi1) if drift_alpha > 0.0 else 0.0
        if phi1 != 0.0 and t - 1 >= off:
            zp += phi1 * z[t - 1]
        if th1 != 0.0:
            zp += th1 * eps[t - 1]
        if D > 0 and m > 1 and Th1 != 0.0 and t >= m:
            zp += Th1 * eps[t - m]
            if th1 != 0.0 and t >= m + 1:
                zp += th1 * Th1 * eps[t - m - 1]

        if d == 0 and D == 0:
            mu = zp
        elif d == 1 and D == 0:
            mu = y[t - 1] + zp
        elif d == 0 and D == 1 and m > 1:
            mu = y[t - m] + zp
        else:
            mu = y[t - 1] + y[t - m] - y[t - m - 1] + zp

        if not np.isfinite(mu) or abs(mu) > 1e14:
            return yhat, eraw, 1e30, False

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t >= t_warm:
            loss += e * e
            loss_n += 1

        e_c = e
        if huber_k > 0.0:
            cap = huber_k * max(sc_h, flr)
            if e_c > cap:
                e_c = cap
            elif e_c < -cap:
                e_c = -cap
        eps[t] = e_c

        if drift_alpha > 0.0 and t >= off:
            zt_c = z[t]
            if huber_k > 0.0:
                cap_d = huber_k * max(sc_h, flr)
                if zt_c - drift_ewma > cap_d:
                    zt_c = drift_ewma + cap_d
                elif zt_c - drift_ewma < -cap_d:
                    zt_c = drift_ewma - cap_d
            drift_ewma = drift_alpha * zt_c + (1.0 - drift_alpha) * drift_ewma

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw, loss / max(loss_n, 1), True


@_njit(cache=True, error_model="numpy")
def _fit_sarima_1step_css_nb(y, m, d, D, allow_ar, drift_alpha, huber_k):
    """Fast CSS grid + coordinate refinement for strictly stable 1-step SARIMA."""
    p_grid = np.array([-0.5, 0.0, 0.4, 0.8]) if allow_ar else np.array([0.0])
    t_grid = np.array([-0.85, -0.55, -0.25, 0.0, 0.3])
    T_grid = np.array([-0.80, -0.45, 0.0]) if (D > 0 and m > 1) else np.array([0.0])

    best_l = 1e30
    bp, bt, bT = 0.0, -0.3, 0.0
    found = False
    for ip in range(len(p_grid)):
        p = p_grid[ip]
        for it in range(len(t_grid)):
            th = t_grid[it]
            for iT in range(len(T_grid)):
                Th = T_grid[iT]
                _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, p, th, Th, drift_alpha, huber_k)
                if ok and lv < best_l:
                    best_l = lv
                    bp, bt, bT = p, th, Th
                    found = True
    if not found:
        return 0.0, 0.0, 0.0, 1e30, False

    for step in (0.12, 0.05):
        if allow_ar:
            for dp in (-step, step):
                np_v = bp + dp
                if -0.92 <= np_v <= 0.94:
                    _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, np_v, bt, bT, drift_alpha, huber_k)
                    if ok and lv < best_l:
                        best_l, bp = lv, np_v
        for dt in (-step, step):
            nt_v = bt + dt
            if -0.94 <= nt_v <= 0.90:
                _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, bp, nt_v, bT, drift_alpha, huber_k)
                if ok and lv < best_l:
                    best_l, bt = lv, nt_v
        if D > 0 and m > 1:
            for dT in (-step, step):
                nT_v = bT + dT
                if -0.90 <= nT_v <= 0.85:
                    _, _, lv, ok = _sarima_filter_1step_nb(y, m, d, D, bp, bt, nT_v, drift_alpha, huber_k)
                    if ok and lv < best_l:
                        best_l, bT = lv, nT_v
    return bp, bt, bT, best_l, True


@_njit(cache=True, error_model="numpy")
def _rls_sar_1step_nb(y, lags, diff_d, lam_rls, ridge0, n_pre):
    """Strictly causal Leaky-SPD Online RLS AR(p)/SAR(p) in levels (d=0) or diffs (d=1).

    Guaranteed SPD covariance matrix (directional trace-bounded forgetting — zero windup!).
    Every single residual e[t] = y[t] - yhat[t] is 100% strictly out-of-sample.
    """
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
    p_lags = len(lags)
    p = 1 + p_lags
    max_lag = 1
    for j in range(p_lags):
        if lags[j] > max_lag:
            max_lag = lags[j]

    z = np.zeros(n, dtype=np.float64)
    if diff_d == 1:
        for t in range(1, n):
            z[t] = y[t] - y[t - 1]
    else:
        for t in range(n):
            z[t] = y[t]

    mu0 = 0.0
    k_init = min(n_pre, max(20, max_lag + 4))
    for t in range(k_init):
        mu0 += z[t]
    mu0 /= max(k_init, 1)
    v0 = 0.0
    for t in range(k_init):
        dv = z[t] - mu0
        v0 += dv * dv
    sd0 = math.sqrt(v0 / max(k_init, 1))
    if sd0 < 1e-12:
        sd0 = 1.0

    p0_diag = np.empty(p, dtype=np.float64)
    p0_diag[0] = 5.0 / max(ridge0, 1e-4)
    for i in range(1, p):
        p0_diag[i] = 1.0 / max(ridge0, 1e-4)
    P = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        P[i, i] = p0_diag[i]
    w = np.zeros(p, dtype=np.float64)
    if diff_d == 0:
        w[0] = mu0
    x = np.empty(p, dtype=np.float64)
    Px = np.empty(p, dtype=np.float64)

    st = diff_d + max_lag
    d0 = 0.0
    for i in range(1, min(n_pre, 30)):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(min(n_pre, 30) - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)
    max_trace = 20.0 * float(np.sum(p0_diag))
    inv_lam = 1.0 / lam_rls

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        x[0] = 1.0
        for j in range(p_lags):
            val = (z[t - lags[j]] - (0.0 if diff_d == 1 else mu0)) / sd0
            if val > 10.0:
                val = 10.0
            elif val < -10.0:
                val = -10.0
            x[1 + j] = val

        pz = 0.0
        for i in range(p):
            pz += w[i] * x[i]

        jcap = 12.0 * max(sc_h, sd0, flr)
        if diff_d == 1:
            if pz > jcap:
                pz = jcap
            elif pz < -jcap:
                pz = -jcap
            mu = y[t - 1] + pz
        else:
            if pz - y[t - 1] > jcap:
                pz = y[t - 1] + jcap
            elif pz - y[t - 1] < -jcap:
                pz = y[t - 1] - jcap
            mu = pz

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e

        err_z = z[t] - pz
        cap = 5.0 * max(sc_h, flr)
        if err_z > cap:
            err_z = cap
        elif err_z < -cap:
            err_z = -cap

        denom = lam_rls
        for i in range(p):
            s = 0.0
            for j in range(p):
                s += P[i, j] * x[j]
            Px[i] = s
            denom += x[i] * s

        if denom > 1e-10 and np.isfinite(denom):
            inv_d = 1.0 / denom
            for i in range(p):
                w[i] += (Px[i] * inv_d) * err_z
            tr = 0.0
            for i in range(p):
                ki = Px[i] * inv_d
                for j in range(p):
                    P[i, j] = P[i, j] - ki * Px[j]
                tr += P[i, i]
            # Only apply exponential forgetting scale when trace is safely bounded (preserves exact SPD!)
            scale_f = inv_lam if tr * inv_lam < max_trace else 1.0
            if scale_f != 1.0:
                for i in range(p):
                    for j in range(p):
                        P[i, j] *= scale_f
            # Tiny diagonal ridge stabilizer keeps P strictly SPD
            for i in range(p):
                P[i, i] += 1e-8 * p0_diag[i]

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw


# ----------------------------------------------------------- Numba MFLES Streaming Kernels


@_njit(cache=True, error_model="numpy")
def _mfles_orthogonal_es_1step_nb(y, periods, K_arr, alpha, beta, phi, gamma_f, ar_phi, huber_k):
    """Pure MFLES-ES: Orthogonal Fourier multi-seasonality + Damped Local Linear Trend + Huber-ES + AR(1).

    Guaranteed unconditionally stable (orthogonal rotation matrices + damped trend + bounded AR).
    ZERO matrix inversion, ZERO covariance windup, ZERO global-regression trend lag!
    """
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)

    n_harm = 0
    for i in range(len(periods)):
        if periods[i] >= 2 and K_arr[i] > 0:
            n_harm += K_arr[i]

    cos_w = np.empty(max(n_harm, 1), dtype=np.float64)
    sin_w = np.empty(max(n_harm, 1), dtype=np.float64)
    ih = 0
    for i in range(len(periods)):
        ms = float(periods[i])
        ks = K_arr[i]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                om = 2.0 * math.pi * float(j) / ms
                cos_w[ih] = math.cos(om)
                sin_w[ih] = math.sin(om)
                ih += 1

    k0 = min(n, 8)
    l = 0.0
    for i in range(k0):
        l += y[i]
    l /= max(k0, 1)
    b = (y[k0 - 1] - y[0]) / max(float(k0 - 1), 1.0) if (beta > 0.0 and k0 >= 2) else 0.0

    s_st = np.zeros(max(n_harm, 1), dtype=np.float64)
    s_star = np.zeros(max(n_harm, 1), dtype=np.float64)
    g_eff = gamma_f / max(float(n_harm), 1.0)

    d0 = 0.0
    c_d = min(n, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(c_d - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    d_err = 0.0
    loss = 0.0
    loss_n = 0
    t_warm = max(10, min(n // 4, 24))

    for t in range(n):
        lt = l + (phi * b if beta > 0.0 else 0.0)
        s_sum = 0.0
        for j in range(n_harm):
            s_sum += s_st[j]
        mu = lt + s_sum + ar_phi * d_err
        if not np.isfinite(mu) or abs(mu) > 1e14:
            return yhat, eraw, 1e30, False
        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t >= t_warm:
            loss += e * e
            loss_n += 1

        e_c = e
        if huber_k > 0.0:
            cap = huber_k * max(sc_h, flr)
            if e_c > cap:
                e_c = cap
            elif e_c < -cap:
                e_c = -cap

        l = lt + alpha * e_c
        if beta > 0.0:
            b = phi * b + beta * e_c
        d_err = ar_phi * d_err + (1.0 - alpha) * e_c

        for j in range(n_harm):
            sj = s_st[j] + g_eff * e_c
            sjs = s_star[j]
            cw = cos_w[j]
            sw = sin_w[j]
            s_st[j] = sj * cw + sjs * sw
            s_star[j] = -sj * sw + sjs * cw

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw, loss / max(loss_n, 1), True


@_njit(cache=True, error_model="numpy")
def _fit_mfles_es_1step_nb(y, periods, K_arr, use_trend, use_ar, huber_k):
    """Fast grid + refinement for orthogonal MFLES-ES (Fourier + Linear Trend + Huber-ES)."""
    a_grid = np.array([0.05, 0.18, 0.42, 0.72, 0.95])
    b_grid = np.array([0.02, 0.12]) if use_trend else np.array([0.0])
    p_grid = np.array([0.85, 0.96]) if use_trend else np.array([1.0])
    g_grid = np.array([0.08, 0.25]) if (len(periods) > 0 and periods[0] >= 2) else np.array([0.0])
    ar_grid = np.array([0.0, 0.35, 0.70]) if use_ar else np.array([0.0])

    best_l = 1e30
    ba, bb, bp, bg, bar = 0.2, 0.0, 1.0, 0.0, 0.0
    found = False
    for ia in range(len(a_grid)):
        a = a_grid[ia]
        for ib in range(len(b_grid)):
            b = b_grid[ib]
            if use_trend and b > a:
                continue
            for ip in range(len(p_grid)):
                p = p_grid[ip]
                for ig in range(len(g_grid)):
                    g = g_grid[ig]
                    for iar in range(len(ar_grid)):
                        ar = ar_grid[iar]
                        _, _, lv, ok = _mfles_orthogonal_es_1step_nb(y, periods, K_arr, a, b, p, g, ar, huber_k)
                        if ok and lv < best_l:
                            best_l = lv
                            ba, bb, bp, bg, bar = a, b, p, g, ar
                            found = True
    return ba, bb, bp, bg, bar, best_l, found


@_njit(cache=True, error_model="numpy")
def _mfles_diff_fourier_spd_nb(y, periods, K_arr, lam_rls, ridge0, n_pre):
    """Leaky-SPD Differenced Online Fourier + AR(3) MFLES (zero trend lag, guaranteed SPD!)."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)

    n_fou = 0
    for s in range(len(periods)):
        if periods[s] >= 2 and K_arr[s] > 0:
            n_fou += 2 * K_arr[s]
    ar_p = 3
    p = 1 + n_fou + ar_p

    omegas = np.empty(max(n_fou // 2, 1), dtype=np.float64)
    oi = 0
    for s in range(len(periods)):
        ms = float(periods[s])
        ks = K_arr[s]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                omegas[oi] = 2.0 * math.pi * float(j) / ms
                oi += 1
    n_om = oi

    dy = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        dy[t] = y[t] - y[t - 1]

    k_init = min(n_pre, 30)
    d0 = 0.0
    for i in range(1, k_init):
        d0 += abs(dy[i])
    sc_h = max(d0 / max(k_init - 1, 1), 1e-10)
    sd0 = max(sc_h * 1.253, 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    p0_diag = np.empty(p, dtype=np.float64)
    p0_diag[0] = 3.0 / max(ridge0, 1e-4)
    for i in range(1, p):
        p0_diag[i] = 1.0 / max(ridge0, 1e-4)
    P = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        P[i, i] = p0_diag[i]
    w = np.zeros(p, dtype=np.float64)
    x = np.empty(p, dtype=np.float64)
    Px = np.empty(p, dtype=np.float64)
    max_trace = 20.0 * float(np.sum(p0_diag))
    inv_lam = 1.0 / lam_rls
    st = ar_p + 2

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        col = 0
        x[col] = 1.0
        col += 1
        tf = float(t)
        for j in range(n_om):
            ang = omegas[j] * tf
            x[col] = math.sin(ang)
            col += 1
            x[col] = math.cos(ang)
            col += 1
        for j in range(1, ar_p + 1):
            val = dy[t - j] / sd0
            if val > 8.0:
                val = 8.0
            elif val < -8.0:
                val = -8.0
            x[col] = val
            col += 1

        p_dy = 0.0
        for i in range(p):
            p_dy += w[i] * x[i]

        jcap = 10.0 * max(sc_h, flr)
        if p_dy > jcap:
            p_dy = jcap
        elif p_dy < -jcap:
            p_dy = -jcap

        mu = y[t - 1] + p_dy
        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e

        err = dy[t] - p_dy
        cap = 5.0 * max(sc_h, flr)
        if err > cap:
            err = cap
        elif err < -cap:
            err = -cap

        denom = lam_rls
        for i in range(p):
            s = 0.0
            for j in range(p):
                s += P[i, j] * x[j]
            Px[i] = s
            denom += x[i] * s

        if denom > 1e-10 and np.isfinite(denom):
            inv_d = 1.0 / denom
            for i in range(p):
                w[i] += (Px[i] * inv_d) * err
            tr = 0.0
            for i in range(p):
                ki = Px[i] * inv_d
                for j in range(p):
                    P[i, j] = P[i, j] - ki * Px[j]
                tr += P[i, i]
            scale_f = inv_lam if tr * inv_lam < max_trace else 1.0
            if scale_f != 1.0:
                for i in range(p):
                    for j in range(p):
                        P[i, j] *= scale_f
            for i in range(p):
                P[i, i] += 1e-8 * p0_diag[i]

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw


@_njit(cache=True, error_model="numpy")
def _mfles_level_fourier_spd_nb(y, periods, K_arr, ar_p, lam_rls, ridge0, n_pre):
    """Leaky-SPD Level Online Fourier + AR(p) MFLES (centered by running EWMA level so no trend drift!)."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)

    n_fou = 0
    for s in range(len(periods)):
        if periods[s] >= 2 and K_arr[s] > 0:
            n_fou += 2 * K_arr[s]
    p = 1 + n_fou + ar_p

    omegas = np.empty(max(n_fou // 2, 1), dtype=np.float64)
    oi = 0
    for s in range(len(periods)):
        ms = float(periods[s])
        ks = K_arr[s]
        if ms >= 2.0 and ks > 0:
            for j in range(1, ks + 1):
                omegas[oi] = 2.0 * math.pi * float(j) / ms
                oi += 1
    n_om = oi

    k_init = min(n_pre, 30)
    mu0 = 0.0
    for i in range(k_init):
        mu0 += y[i]
    mu0 /= max(k_init, 1)
    v0 = 0.0
    for i in range(k_init):
        dv = y[i] - mu0
        v0 += dv * dv
    sd0 = math.sqrt(v0 / max(k_init, 1))
    if sd0 < 1e-12:
        sd0 = 1.0
    d0 = 0.0
    for i in range(1, k_init):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(k_init - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    p0_diag = np.empty(p, dtype=np.float64)
    p0_diag[0] = 5.0 / max(ridge0, 1e-4)
    for i in range(1, p):
        p0_diag[i] = 1.0 / max(ridge0, 1e-4)
    P = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        P[i, i] = p0_diag[i]
    w = np.zeros(p, dtype=np.float64)
    w[0] = mu0
    x = np.empty(p, dtype=np.float64)
    Px = np.empty(p, dtype=np.float64)
    max_trace = 20.0 * float(np.sum(p0_diag))
    inv_lam = 1.0 / lam_rls
    st = max(ar_p + 1, 2)

    for t in range(n):
        if t < st:
            mu = y[t - 1] if t > 0 else y[0]
            yhat[t] = mu
            eraw[t] = y[t] - mu
            continue

        col = 0
        x[col] = 1.0
        col += 1
        tf = float(t)
        for j in range(n_om):
            ang = omegas[j] * tf
            x[col] = math.sin(ang)
            col += 1
            x[col] = math.cos(ang)
            col += 1
        for j in range(1, ar_p + 1):
            val = (y[t - j] - mu0) / sd0
            if val > 10.0:
                val = 10.0
            elif val < -10.0:
                val = -10.0
            x[col] = val
            col += 1

        mu = 0.0
        for i in range(p):
            mu += w[i] * x[i]

        jcap = 12.0 * max(sc_h, sd0, flr)
        if mu - y[t - 1] > jcap:
            mu = y[t - 1] + jcap
        elif mu - y[t - 1] < -jcap:
            mu = y[t - 1] - jcap

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e

        cap = 5.0 * max(sc_h, flr)
        ec = cap if e > cap else (-cap if e < -cap else e)

        denom = lam_rls
        for i in range(p):
            s = 0.0
            for j in range(p):
                s += P[i, j] * x[j]
            Px[i] = s
            denom += x[i] * s

        if denom > 1e-10 and np.isfinite(denom):
            inv_d = 1.0 / denom
            for i in range(p):
                w[i] += (Px[i] * inv_d) * ec
            tr = 0.0
            for i in range(p):
                ki = Px[i] * inv_d
                for j in range(p):
                    P[i, j] = P[i, j] - ki * Px[j]
                tr += P[i, i]
            scale_f = inv_lam if tr * inv_lam < max_trace else 1.0
            if scale_f != 1.0:
                for i in range(p):
                    for j in range(p):
                        P[i, j] *= scale_f
            for i in range(p):
                P[i, i] += 1e-8 * p0_diag[i]

        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

    return yhat, eraw


@_njit(cache=True, error_model="numpy")
def _theta_1step_nb(y, m, sea_mode, theta, dynamic, alpha, phi, huber_k, ar_phi):
    """Strictly causal 1-step Fiorucci et al. (2016) STM/OTM/DSTM/DOTM with optional AR(1) error."""
    n = len(y)
    yhat = np.empty(n, dtype=np.float64)
    eraw = np.empty(n, dtype=np.float64)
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

    l_ses = l0
    sum_x = 0.0
    sum_y = 0.0
    sum_xy = 0.0
    sum_xx = 0.0
    B_t = 0.0
    gamma_s = 0.08
    drift_w = 1.0 - (1.0 / theta)
    one_m_a = 1.0 - alpha
    pow_a = 1.0
    prev_e = 0.0

    d0 = 0.0
    c_d = min(n, 30)
    for i in range(1, c_d):
        d0 += abs(y[i] - y[i - 1])
    sc_h = max(d0 / max(c_d - 1, 1), 1e-10)
    flr = max(1e-12, 1e-10 * sc_h)

    t_warm = max(2 * m, 12) if (sea_mode > 0 and m > 1) else 8
    loss = 0.0
    loss_n = 0

    for t in range(n):
        idx = t % m if m > 1 else 0
        s_t = s_buf[idx]
        base_lag = (1.0 - pow_a) / max(alpha, 1e-4)
        mu_des = l_ses + drift_w * B_t * base_lag * phi
        mu0 = mu_des if sea_mode == 0 else (mu_des + s_t if sea_mode == 1 else mu_des * s_t)
        mu = mu0 + ar_phi * prev_e
        if not np.isfinite(mu) or abs(mu) > 1e14:
            return yhat, eraw, 1e30, False

        yhat[t] = mu
        e = y[t] - mu
        eraw[t] = e
        if t >= t_warm:
            loss += e * e
            loss_n += 1

        e_raw0 = y[t] - mu0
        e_st = e_raw0
        if huber_k > 0.0:
            cap = huber_k * max(sc_h, flr)
            if e_st > cap:
                e_st = cap
            elif e_st < -cap:
                e_st = -cap
        prev_e = e_st
        sc_h = max(0.10 * min(abs(e), 4.0 * max(sc_h, flr)) + 0.90 * sc_h, flr)

        y_rob = mu0 + e_st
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

    return yhat, eraw, loss / max(loss_n, 1), True


@_njit(cache=True, error_model="numpy")
def _fit_theta_1step_nb(y, m, sea_mode, dynamic, phi, huber_k, use_ar):
    """Fast grid + AR refinement for strictly causal 1-step Dynamic Optimized Theta."""
    a_grid = np.array([0.05, 0.18, 0.42, 0.72, 0.94])
    th_grid = np.array([1.25, 2.0, 3.5])
    best_l = 1e30
    ba, bth = 0.25, 2.0
    found = False
    for ia in range(len(a_grid)):
        for it in range(len(th_grid)):
            _, _, lv, ok = _theta_1step_nb(y, m, sea_mode, th_grid[it], dynamic, a_grid[ia], phi, huber_k, 0.0)
            if ok and lv < best_l:
                best_l = lv
                ba = a_grid[ia]
                bth = th_grid[it]
                found = True
    if not found:
        return 0.25, 2.0, 0.0, 1e30, False
    bar = 0.0
    if use_ar and len(y) >= 24:
        for cand_ar in (-0.4, 0.25, 0.55, 0.80):
            _, _, lv, ok = _theta_1step_nb(y, m, sea_mode, bth, dynamic, ba, phi, huber_k, cand_ar)
            if ok and lv < best_l * 0.995:
                best_l = lv
                bar = cand_ar
    return ba, bth, bar, best_l, True


# ----------------------------------------------------------- Shared Online Hedge Streaming Driver


class _StreamExpert:
    """One strictly causal 1-step streaming expert (ARIMA or MFLES family)."""

    def __init__(self, kind: str, q_rule: str = "split_exact_capped", max_hist: int = 650, **cfg: Any) -> None:
        self.kind = kind
        self.q_rule = q_rule
        self.max_hist = int(max_hist)
        self.cfg = cfg
        self.cv_wis: float = np.nan
        self._hist: list[float] = []
        self._params: Any = None
        self._active: bool = False

    def fit(self, h: np.ndarray) -> bool:
        self._hist = [float(v) for v in h[-self.max_hist:]]
        hc = np.asarray(self._hist, dtype=np.float64)
        n_p = len(hc)
        if n_p < 6:
            return False

        if self.kind == "sarima":
            m = int(self.cfg["m"])
            d = int(self.cfg["d"])
            D = int(self.cfg["D"])
            allow_ar = bool(self.cfg["allow_ar"])
            drift_a = float(self.cfg.get("drift_alpha", 0.0))
            huber_k = float(self.cfg.get("huber_k", 0.0))
            tf = str(self.cfg.get("transform", "none"))
            if D > 0 and (m <= 1 or n_p < 2 * m + 4):
                return False
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            bp, bt, bT, _, ok = _fit_sarima_1step_css_nb(yw, m if D > 0 else 1, d, D, allow_ar, drift_a, huber_k)
            if not ok:
                return False
            self._params = (m if D > 0 else 1, d, D, bp, bt, bT, drift_a, huber_k, tf, bounds)

        elif self.kind == "sarima_phase":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 2 * m + 4:
                return False
            bp, bt, bT, _, ok = _fit_sarima_1step_css_nb(hc, m, 1, 1, True, 0.0, 5.0)
            if not ok:
                return False
            self._params = (m, bp, bt, bT)

        elif self.kind == "rls_sar":
            lags = np.asarray(self.cfg["lags"], dtype=np.int64)
            diff_d = int(self.cfg["diff_d"])
            lam_rls = float(self.cfg["lam_rls"])
            ridge0 = float(self.cfg["ridge0"])
            tf = str(self.cfg.get("transform", "none"))
            max_l = int(np.max(lags)) if len(lags) else 1
            if n_p < max_l + diff_d + 10:
                return False
            _, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            self._params = (lags, diff_d, lam_rls, ridge0, tf, bounds)

        elif self.kind == "rw_vol":
            self._params = (float(self.cfg.get("lam_v", 0.12)),)

        elif self.kind == "sticky_rw":
            self._params = (int(self.cfg.get("win", 200)),)

        elif self.kind == "mfles_es":
            periods = np.asarray(self.cfg["periods"], dtype=np.int64)
            K_arr = np.asarray(self.cfg["K_arr"], dtype=np.int64)
            use_trend = bool(self.cfg["use_trend"])
            use_ar = bool(self.cfg["use_ar"])
            huber_k = float(self.cfg.get("huber_k", 5.0))
            tf = str(self.cfg.get("transform", "none"))
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            ba, bb, bp, bg, bar, _, ok = _fit_mfles_es_1step_nb(yw, periods, K_arr, use_trend, use_ar, huber_k)
            if not ok:
                return False
            self._params = (periods, K_arr, ba, bb, bp, bg, bar, huber_k, tf, bounds)

        elif self.kind == "mfles_es_phase":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 2 * m + 4:
                return False
            periods = np.array([m], dtype=np.int64)
            K_arr = np.array([min(4, m // 2)], dtype=np.int64)
            ba, bb, bp, bg, bar, _, ok = _fit_mfles_es_1step_nb(hc, periods, K_arr, True, True, 5.0)
            if not ok:
                return False
            self._params = (m, periods, K_arr, ba, bb, bp, bg, bar)

        elif self.kind == "level_mfles":
            periods = np.asarray(self.cfg["periods"], dtype=np.int64)
            K_arr = np.asarray(self.cfg["K_arr"], dtype=np.int64)
            ar_p = int(self.cfg["ar_p"])
            lam_rls = float(self.cfg["lam_rls"])
            ridge0 = float(self.cfg["ridge0"])
            tf = str(self.cfg.get("transform", "none"))
            if n_p < max(16, ar_p + 10):
                return False
            _, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            self._params = (periods, K_arr, ar_p, lam_rls, ridge0, tf, bounds)

        elif self.kind == "diff_mfles":
            periods = np.asarray(self.cfg["periods"], dtype=np.int64)
            K_arr = np.asarray(self.cfg["K_arr"], dtype=np.int64)
            lam_rls = float(self.cfg["lam_rls"])
            ridge0 = float(self.cfg["ridge0"])
            tf = str(self.cfg.get("transform", "none"))
            if n_p < 16:
                return False
            _, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            self._params = (periods, K_arr, lam_rls, ridge0, tf, bounds)

        elif self.kind == "theta_1step":
            m = int(self.cfg["m"])
            sea_mode = int(self.cfg["sea_mode"])
            dynamic = bool(self.cfg["dynamic"])
            phi = float(self.cfg["phi"])
            huber_k = float(self.cfg.get("huber_k", 0.0))
            use_ar = bool(self.cfg.get("use_ar", False))
            tf = str(self.cfg.get("transform", "none"))
            if sea_mode > 0 and (m <= 1 or n_p < 2 * m + 4):
                return False
            if sea_mode == 2 and float(np.min(hc)) <= 0.0:
                return False
            yw, bounds, ok_tf = self._transform_fit(hc, tf)
            if not ok_tf:
                return False
            ba, bth, bar, _, ok = _fit_theta_1step_nb(yw, m if sea_mode > 0 else 1, sea_mode, dynamic, phi, huber_k, use_ar)
            if not ok:
                return False
            self._params = (m if sea_mode > 0 else 1, sea_mode, bth, dynamic, ba, phi, huber_k, bar, tf, bounds)

        elif self.kind == "theta_phase":
            m = int(self.cfg["m"])
            if m <= 1 or n_p < 2 * m + 4:
                return False
            ba, bth, bar, _, ok = _fit_theta_1step_nb(hc, m, 1, True, 0.92, 5.0, True)
            if not ok:
                return False
            self._params = (m, bth, ba, bar)

        elif self.kind == "tsb":
            if float(np.min(hc)) < 0.0:
                return False
            zf = float(np.mean(hc <= 1e-12))
            if zf < 0.08 or zf > 0.995:
                return False
            self._params = (zf,)

        else:
            return False

        self._active = True
        self._compute_cv(hc)
        return True

    @staticmethod
    def _transform_fit(h: np.ndarray, tf: str) -> tuple[np.ndarray, tuple[float, float], bool]:
        if tf == "log":
            if float(np.min(h)) <= 0.0:
                return h, (0.0, 0.0), False
            lh = np.log(h)
            if float(np.max(lh) - np.min(lh)) > 12.0:
                return h, (0.0, 0.0), False
            return lh, (float(np.min(lh)) - 3.0, float(np.max(lh)) + 3.0), True
        if tf == "sqrt":
            if float(np.min(h)) < 0.0:
                return h, (0.0, 0.0), False
            return 2.0 * (np.sqrt(np.maximum(h, 0.0)) - 1.0), (0.0, 0.0), True
        return h, (0.0, 0.0), True

    @staticmethod
    def _apply_tf(arr: np.ndarray, tf: str) -> np.ndarray:
        if tf == "log":
            return np.log(np.maximum(arr, 1e-9))
        if tf == "sqrt":
            return 2.0 * (np.sqrt(np.maximum(arr, 0.0)) - 1.0)
        return arr

    @staticmethod
    def _invert_tf(lo: np.ndarray, hi: np.ndarray, pt: np.ndarray, tf: str, bounds: tuple[float, float]):
        if tf == "log":
            return (
                np.exp(np.clip(lo, bounds[0], bounds[1])),
                np.exp(np.clip(hi, bounds[0], bounds[1])),
                np.exp(np.clip(pt, bounds[0], bounds[1])),
            )
        if tf == "sqrt":
            return (
                np.maximum(0.0, 0.5 * lo + 1.0) ** 2,
                np.maximum(0.0, 0.5 * hi + 1.0) ** 2,
                np.maximum(0.0, 0.5 * pt + 1.0) ** 2,
            )
        return lo, hi, pt

    def _run_on(
        self,
        y_pre: np.ndarray,
        rev_in_batch: list[float],
        B: int,
        alphas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        A = len(alphas)
        n_p = len(y_pre)
        q_lv = np.concatenate([alphas / 2.0, 1.0 - alphas / 2.0, np.array([0.5], dtype=np.float64)])
        y_pad = np.empty(B, dtype=np.float64)
        for j in range(B):
            if j < len(rev_in_batch):
                y_pad[j] = rev_in_batch[j]
            else:
                y_pad[j] = y_pad[j - 1] if j > 0 else float(y_pre[-1])

        lam_v = 0.15 if n_p < 200 else 0.10

        if self.kind == "sarima":
            m, d, D, bp, bt, bT, drift_a, hk, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _sarima_filter_1step_nb(full, m, d, D, bp, bt, bT, drift_a, hk)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr)
            st_i = min(n_p - 4, max(d + (2 * m if D > 0 and m > 1 else 0) + 2, 4)) if n_p > 8 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "sarima_phase":
            m, bp, bt, bT = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _sarima_filter_1step_nb(full, m, 1, 1, bp, bt, bT, 0.0, 5.0)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "rls_sar":
            lags, diff_d, lam_rls, ridge0, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw = _rls_sar_1step_nb(full, lags, diff_d, lam_rls, ridge0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr)
            max_l = int(np.max(lags)) + diff_d + 4
            st_i = min(n_p - 4, max_l) if n_p > 8 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "rw_vol":
            (lv_rw,) = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat = np.empty(len(full), dtype=np.float64)
            yhat[0] = full[0]
            yhat[1:] = full[:-1]
            eraw = full - yhat
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            z_all, s_all = _vol_standardize(eraw[1:], lv_rw, 4.0, 20.0, flr)
            qv = _conformal_quantiles(z_all[: max(n_p - 1, 1)][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p - 1 : n_p - 1 + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "sticky_rw":
            (win,) = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat = np.empty(len(full), dtype=np.float64)
            yhat[0] = full[0]
            yhat[1:] = full[:-1]
            eraw = full - yhat
            k_flat = min(16, n_p)
            if k_flat >= 6 and float(np.ptp(y_pre[-k_flat:])) <= 1e-12 * max(float(np.max(np.abs(y_pre))), 1.0):
                mu_b = yhat[n_p : n_p + B]
                return np.tile(mu_b, (A, 1)), np.tile(mu_b, (A, 1)), mu_b.copy()
            diffs_pre = eraw[1:n_p][-win:]
            qv = _conformal_quantiles(diffs_pre, q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None],
                mu_b[None, :] + qv[A : 2 * A, None],
                mu_b + float(qv[2 * A]),
            )

        if self.kind == "mfles_es":
            periods, K_arr, ba, bb, bp, bg, bar, hk, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _mfles_orthogonal_es_1step_nb(full, periods, K_arr, ba, bb, bp, bg, bar, hk)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr)
            st_i = min(n_p - 2, 6) if n_p > 8 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "mfles_es_phase":
            m, periods, K_arr, ba, bb, bp, bg, bar = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _mfles_orthogonal_es_1step_nb(full, periods, K_arr, ba, bb, bp, bg, bar, 5.0)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        if self.kind == "level_mfles":
            periods, K_arr, ar_p, lam_rls, ridge0, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw = _mfles_level_fourier_spd_nb(full, periods, K_arr, ar_p, lam_rls, ridge0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr)
            st_i = min(n_p - 4, max(ar_p + 6, 10)) if n_p > 12 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "diff_mfles":
            periods, K_arr, lam_rls, ridge0, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw = _mfles_diff_fourier_spd_nb(full, periods, K_arr, lam_rls, ridge0, n_p)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr)
            st_i = min(n_p - 4, 10) if n_p > 12 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "theta_1step":
            m, sea_mode, bth, dyn, ba, phi, hk, bar, tf, bounds = self._params
            full = np.concatenate([self._apply_tf(y_pre, tf), self._apply_tf(y_pad, tf)])
            yhat, eraw, _, _ = _theta_1step_nb(full, m, sea_mode, bth, dyn, ba, phi, hk, bar)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(full[:n_p]))))
            z_all, s_all = _vol_standardize(eraw, lam_v, 4.0, 20.0, flr)
            st_i = min(n_p - 4, max(2 * m if (sea_mode > 0 and m > 1) else 6, 6)) if n_p > 10 else 0
            qv = _conformal_quantiles(z_all[st_i:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            pt = mu_b + sc_b * float(qv[2 * A])
            lo = mu_b[None, :] + qv[:A, None] * sc_b[None, :]
            hi = mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :]
            return self._invert_tf(lo, hi, pt, tf, bounds)

        if self.kind == "theta_phase":
            m, bth, ba, bar = self._params
            full = np.concatenate([y_pre, y_pad])
            yhat, eraw, _, _ = _theta_1step_nb(full, m, 1, bth, True, ba, 0.92, 5.0, bar)
            flr = max(1e-12, 1e-10 * float(np.mean(np.abs(y_pre))))
            g_sc = max(float(np.mean(np.abs(eraw[m:n_p]))), flr) if n_p > m else flr
            ph_sc = np.full(m, g_sc)
            for ph in range(m):
                vals = np.abs(eraw[m + ph : n_p : m])
                if len(vals) >= 2:
                    ph_sc[ph] = max(0.7 * float(np.mean(vals[: min(6, len(vals))])) + 0.3 * g_sc, flr)
            z_all, s_all = _phase_vol_loop_nb(eraw, m, flr, ph_sc)
            qv = _conformal_quantiles(z_all[m:n_p][-400:], q_lv, self.q_rule)
            mu_b = yhat[n_p : n_p + B]
            sc_b = s_all[n_p : n_p + B]
            return (
                mu_b[None, :] + qv[:A, None] * sc_b[None, :],
                mu_b[None, :] + qv[A : 2 * A, None] * sc_b[None, :],
                mu_b + sc_b * float(qv[2 * A]),
            )

        # tsb
        (zf,) = self._params
        full = np.concatenate([y_pre, y_pad])
        p_d = max(0.01, 1.0 - zf)
        pos_h = y_pre[y_pre > 1e-12]
        z_d = float(np.mean(pos_h)) if len(pos_h) else 0.0
        yhat = np.empty(len(full), dtype=np.float64)
        for t in range(len(full)):
            yhat[t] = p_d * z_d
            yt = float(full[t]) if np.isfinite(full[t]) else 0.0
            if yt > 1e-12:
                p_d = 0.15 + 0.85 * p_d
                z_d = 0.15 * yt + 0.85 * z_d
            else:
                p_d *= 0.85
        eraw = full - yhat
        qv_e = _conformal_quantiles(eraw[:n_p][-400:], q_lv, self.q_rule)
        qv_y = _conformal_quantiles(y_pre[-400:], q_lv, self.q_rule)
        mu_b = yhat[n_p : n_p + B]
        lo = np.maximum(0.0, 0.5 * (mu_b[None, :] + qv_e[:A, None]) + 0.5 * qv_y[:A, None])
        hi = np.maximum(lo, 0.5 * (mu_b[None, :] + qv_e[A : 2 * A, None]) + 0.5 * qv_y[A : 2 * A, None])
        pt = np.maximum(0.0, 0.5 * mu_b + 0.5 * float(qv_y[2 * A]))
        return lo, hi, pt

    def _compute_cv(self, h: np.ndarray) -> None:
        if len(h) < 12:
            self.cv_wis = np.nan
            return
        kv = int(min(18, max(4, len(h) // 4)))
        p_tr = h[:-kv]
        yv = h[-kv:]
        try:
            lo, hi, pt = self._run_on(p_tr, list(yv[:-1]), kv, np.array([0.1, 0.5], dtype=np.float64))
            self.cv_wis = _quick_cv_wis(yv, lo[0], hi[0], lo[1], hi[1], pt)
        except Exception:
            self.cv_wis = np.nan

    def predict_batch(self, rev_in_batch: list[float], B: int, alphas: np.ndarray):
        lo, hi, pt = self._run_on(np.asarray(self._hist, dtype=np.float64), rev_in_batch, B, alphas)
        lo = np.sort(lo, axis=0)
        hi = np.sort(hi, axis=0)[::-1]
        return lo, hi, pt

    def update_batch(self, y_new: np.ndarray) -> None:
        for v in y_new:
            if np.isfinite(v):
                self._hist.append(float(v))
        if len(self._hist) > self.max_hist + 100:
            self._hist = self._hist[-self.max_hist:]


class _OnlineConformalHedge:
    """Exact dual-scale cumulative relative-excess pinball Hedge with CV prior & Q_all batch cache."""

    _HEDGE_ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)

    def __init__(
        self,
        discount: float = 0.85,
        discount_slow: float = 0.985,
        discount_mix: float = 0.35,
        eta: float = 1.5,
        wmed_blend: float = 0.25,
        winsor_k: float = 4.0,
        prior_n: float = 8.0,
        hist_cv_eta: float = 2.5,
        q_rule: str = "recency_geb",
    ) -> None:
        self.discount = float(discount)
        self.discount_slow = float(discount_slow)
        self.discount_mix = float(discount_mix)
        self.eta = float(eta)
        self.wmed_blend = float(wmed_blend)
        self.winsor_k = float(winsor_k)
        self.prior_n = float(prior_n)
        self.hist_cv_eta = float(hist_cv_eta)
        self.q_rule = str(q_rule)
        self._experts: list[_StreamExpert] = []
        self._S: np.ndarray | None = None
        self._cnt: np.ndarray | None = None
        self._S_sl: np.ndarray | None = None
        self._cnt_sl: np.ndarray | None = None
        self._prior: np.ndarray | None = None
        self._q_grid: np.ndarray | None = None
        self._nonneg_hist: bool = False
        self._scale_mag: float = 1.0
        self._is_rescaled: bool = False
        self._hist_tail: float = 0.0
        self._const_val: float | None = None
        self._last_cache: tuple[Any, np.ndarray, np.ndarray] | None = None

    def fit_experts(self, y_raw: np.ndarray, experts: list[_StreamExpert]) -> "_OnlineConformalHedge":
        y = np.asarray(y_raw, dtype=np.float64).ravel()
        self._nonneg_hist = bool(y.size > 0 and float(np.min(y)) >= 0.0)
        s_mag = float(np.max(np.abs(y))) if y.size else 1.0
        self._is_rescaled = s_mag > 1e5 or (0.0 < s_mag < 1e-2)
        self._scale_mag = s_mag if self._is_rescaled else 1.0
        yw = y / self._scale_mag if self._is_rescaled else y
        self._hist_tail = float(yw[-1]) if yw.size else 0.0
        self._const_val = (
            float(yw[-1])
            if (len(yw) >= 10 and float(np.max(np.abs(np.diff(yw[-min(len(yw), 200):])))) <= 1e-12)
            else None
        )

        max_e = max((ex.max_hist for ex in experts), default=650)
        y_fit = yw[-max_e:] if len(yw) > max_e else yw

        active: list[_StreamExpert] = []
        for ex in experts:
            try:
                if ex.fit(y_fit):
                    active.append(ex)
            except Exception:
                continue
        if not active:
            fb = _StreamExpert("sticky_rw", q_rule=self.q_rule, win=200)
            fb.fit(y_fit)
            active.append(fb)
        self._experts = active

        K = len(active)
        self._q_grid = np.array(
            [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
             0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99],
            dtype=np.float64,
        )
        nq = len(self._q_grid)
        self._S = np.zeros((nq, K), dtype=np.float64)
        self._cnt = np.zeros((nq, K), dtype=np.float64)
        self._S_sl = np.zeros((nq, K), dtype=np.float64)
        self._cnt_sl = np.zeros((nq, K), dtype=np.float64)

        prior = np.ones(K, dtype=np.float64)
        cvs = np.array([e.cv_wis for e in active], dtype=np.float64)
        fin = np.isfinite(cvs) & (cvs >= 0.0)
        if np.any(fin):
            best_cv = max(float(np.min(cvs[fin])), 1e-9)
            for ki in range(K):
                if fin[ki]:
                    prior[ki] = math.exp(-self.hist_cv_eta * min(3.0, max(0.0, (cvs[ki] - best_cv) / best_cv)))
                else:
                    prior[ki] = 0.25
        self._prior = prior
        self._last_cache = None
        return self

    def _weights(self) -> np.ndarray:
        nq, K = self._S.shape
        if K == 1:
            return np.ones((nq, 1), dtype=np.float64)
        has = self._cnt > 0.0
        has_sl = self._cnt_sl > 0.0
        eta_v = self.eta
        dmix = self.discount_mix
        pn = self.prior_n
        # Pool lower quantiles (0..10), median (11), upper quantiles (12..22)
        groups = [np.arange(0, 11)] * 11 + [np.array([11])] + [np.arange(12, 23)] * 11

        with np.errstate(all="ignore"):
            mean_l = np.where(has, self._S / np.maximum(self._cnt, 1e-12), np.inf)
            best_l = mean_l.min(axis=1, keepdims=True)
            pos = np.isfinite(best_l) & (best_l > 0.0)
            E = np.where(
                has & pos,
                (mean_l - best_l) / np.where(pos, best_l, 1.0),
                np.where(has, np.where(mean_l <= best_l, 0.0, 1e6), np.nan),
            )
            mean_sl = np.where(has_sl, self._S_sl / np.maximum(self._cnt_sl, 1e-12), np.inf)
            best_sl = mean_sl.min(axis=1, keepdims=True)
            pos_sl = np.isfinite(best_sl) & (best_sl > 0.0)
            E_sl = np.where(
                has_sl & pos_sl,
                (mean_sl - best_sl) / np.where(pos_sl, best_sl, 1.0),
                np.where(has_sl, np.where(mean_sl <= best_sl, 0.0, 1e6), np.nan),
            )
            W = np.empty((nq, K), dtype=np.float64)
            for q in range(nq):
                g = groups[q]
                e = E[g]
                c = self._cnt[g]
                mf = np.isfinite(e)
                km = mf.sum(axis=0)
                ep = np.where(km > 0, np.where(mf, e, 0.0).sum(axis=0) / np.maximum(km, 1.0), np.inf)
                cp = np.where(km > 0, np.where(mf, c, 0.0).sum(axis=0) / np.maximum(km, 1.0), 0.0)
                wq_f = np.exp(-np.clip(eta_v * cp * ep, 0.0, 60.0))
                wq_f = np.where(km > 0, wq_f, 0.0)

                e_s = E_sl[g]
                c_s = self._cnt_sl[g]
                ms = np.isfinite(e_s)
                kms = ms.sum(axis=0)
                ep_s = np.where(kms > 0, np.where(ms, e_s, 0.0).sum(axis=0) / np.maximum(kms, 1.0), np.inf)
                cp_s = np.where(kms > 0, np.where(ms, c_s, 0.0).sum(axis=0) / np.maximum(kms, 1.0), 0.0)
                wq_s = np.exp(-np.clip(eta_v * cp_s * ep_s, 0.0, 60.0))
                wq_s = np.where(kms > 0, wq_s, 0.0)

                sf = float(np.sum(np.where(np.isfinite(wq_f), wq_f, 0.0)))
                ss = float(np.sum(np.where(np.isfinite(wq_s), wq_s, 0.0)))
                if sf > 0.0 and ss > 0.0 and dmix > 0.0 and bool(np.all(pos[g])):
                    W[q] = (1.0 - dmix) * (wq_f / sf) + dmix * (wq_s / ss)
                elif sf > 0.0:
                    W[q] = wq_f / sf
                else:
                    W[q] = self._prior / max(float(self._prior.sum()), 1e-12)
                if pn > 0.0 and sf > 0.0:
                    W[q] = W[q] * (self._prior ** (pn / (pn + cp)))
                sw = float(np.sum(np.where(np.isfinite(W[q]), W[q], 0.0)))
                if sw > 0.0:
                    W[q] = np.where(np.isfinite(W[q]), W[q], 0.0) / sw
                else:
                    W[q] = self._prior / max(float(self._prior.sum()), 1e-12)
        return W

    def _collect_Q(self, rev_in_batch: list[float], B: int, alphas: np.ndarray):
        q_set = {0.5}
        for a in alphas:
            q_set.add(round(0.5 * float(a), 10))
            q_set.add(round(1.0 - 0.5 * float(a), 10))
        qs = np.array(sorted(q_set), dtype=np.float64)
        nq = len(qs)
        K = len(self._experts)
        Q_all = np.empty((nq, K, B), dtype=np.float64)
        al_arr = np.asarray(alphas, dtype=np.float64)
        pairs = []
        lo_pos = {}
        hi_pos = {}
        for j, a in enumerate(al_arr):
            li = int(np.argmin(np.abs(qs - 0.5 * a)))
            ui = int(np.argmin(np.abs(qs - (1.0 - 0.5 * a))))
            pairs.append((li, ui))
            lo_pos[j] = li
            hi_pos[j] = ui
        med_i = int(np.argmin(np.abs(qs - 0.5)))

        for k, ex in enumerate(self._experts):
            try:
                lo_k, hi_k, pt_k = ex.predict_batch(rev_in_batch, B, al_arr)
                Q_all[med_i, k, :] = pt_k
                for j in range(len(al_arr)):
                    Q_all[lo_pos[j], k, :] = lo_k[j]
                    Q_all[hi_pos[j], k, :] = hi_k[j]
            except Exception:
                Q_all[:, k, :] = self._hist_tail
        return qs, Q_all, pairs, med_i

    def forecast_batch(self, prefix: np.ndarray, alphas: tuple[float, ...], nonnegative: bool = False):
        B = len(prefix)
        A = len(alphas)
        rev = [float(v) / self._scale_mag for v in prefix[:-1]] if B > 1 else []
        if self._const_val is not None:
            if all(abs(v - self._const_val) <= 1e-12 for v in rev):
                cv = self._const_val * self._scale_mag
                if nonnegative or self._nonneg_hist:
                    cv = max(cv, 0.0)
                self._last_cache = None
                return np.full((B, A), cv), np.full((B, A), cv), np.full(B, cv)

        al_arr = np.asarray(alphas, dtype=np.float64)
        qs, Q_all, pairs, med_i = self._collect_Q(rev, B, al_arr)

        # Cache Q_all for instant reuse by learn_batch when standard 11-alpha grid was evaluated!
        if len(qs) == len(self._q_grid) and float(np.max(np.abs(qs - self._q_grid))) < 1e-9:
            self._last_cache = ((B, tuple(rev)), qs, Q_all.copy())
        else:
            self._last_cache = None

        if self.winsor_k > 0.0 and len(self._experts) >= 3:
            Q_all = _winsorize_2d_nb(Q_all, self.winsor_k)

        W_full = self._weights()
        q_idx = np.array([int(np.argmin(np.abs(self._q_grid - q))) for q in qs], dtype=np.int64)
        W_use = W_full[q_idx]

        Q_mean = np.einsum("qk,qkb->qb", W_use, Q_all)
        if self.wmed_blend > 0.0 and len(self._experts) >= 3:
            Q_med = np.empty_like(Q_mean)
            for b in range(B):
                Q_med[:, b] = _wmedian_rows_nb(Q_all[:, :, b], W_use)
            Q_comb = (1.0 - self.wmed_blend) * Q_mean + self.wmed_blend * Q_med
        else:
            Q_comb = Q_mean

        Q_comb = np.sort(Q_comb, axis=0)
        if self._is_rescaled:
            Q_comb = Q_comb * self._scale_mag
        if nonnegative or self._nonneg_hist:
            Q_comb = np.maximum(Q_comb, 0.0)

        pt = Q_comb[med_i].copy()
        lo = np.empty((B, A), dtype=np.float64)
        hi = np.empty((B, A), dtype=np.float64)
        for j, (li, ui) in enumerate(pairs):
            lo[:, j] = np.minimum(Q_comb[li], pt)
            hi[:, j] = np.maximum(Q_comb[ui], pt)
        order_a = np.argsort(al_arr)
        if np.all(order_a == np.arange(A)):
            lo = np.maximum.accumulate(lo, axis=1)
            hi = np.minimum.accumulate(hi, axis=1)
            lo = np.minimum(lo, pt[:, None])
            hi = np.maximum(hi, pt[:, None])
        return lo, hi, pt

    def learn_batch(self, y_new: np.ndarray) -> None:
        yv = np.asarray(y_new, dtype=np.float64).ravel()
        if yv.size == 0:
            return
        if float(np.min(yv)) < 0.0:
            self._nonneg_hist = False
        yw = yv / self._scale_mag if self._is_rescaled else yv
        if self._const_val is not None:
            if np.any(np.abs(yw - self._const_val) > 1e-12):
                self._const_val = None
            else:
                for ex in self._experts:
                    ex.update_batch(yw)
                self._hist_tail = float(yw[-1])
                self._last_cache = None
                return

        B = len(yw)
        rev = [float(v) for v in yw[:-1]] if B > 1 else []
        key = (B, tuple(rev))
        if self._last_cache is not None and self._last_cache[0] == key:
            _, qs, Q_all = self._last_cache
        else:
            qs, Q_all, _, _ = self._collect_Q(rev, B, self._HEDGE_ALPHAS)
        self._last_cache = None

        for t in range(B):
            yt = float(yw[t])
            if not np.isfinite(yt):
                continue
            self._S *= self.discount
            self._cnt *= self.discount
            self._S_sl *= self.discount_slow
            self._cnt_sl *= self.discount_slow
            for qi in range(len(qs)):
                losses = _pinball(Q_all[qi, :, t], yt, qs[qi])
                fin = np.isfinite(losses)
                if np.any(fin):
                    self._S[qi] += np.where(fin, losses, 0.0)
                    self._cnt[qi] += np.where(fin, 1.0, 0.0)
                    self._S_sl[qi] += np.where(fin, losses, 0.0)
                    self._cnt_sl[qi] += np.where(fin, 1.0, 0.0)

        for ex in self._experts:
            ex.update_batch(yw)
        self._hist_tail = float(yw[-1])


# ----------------------------------------------------------- Bank Factories


def build_arima_streaming_engine(
    y: np.ndarray,
    m_decl: int,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure-ARIMA/SARIMA + Online RLS-AR/SAR streaming conformal engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)
    m_use = m_decl if (m_decl > 1 and n >= 2 * m_decl + 4) else _detect_season(arr, 1)
    m_sup = _detect_super_season(arr, m_use)
    if m_sup == m_use or n < 2 * m_sup + 4:
        m_sup = 1
    mh = max(650, 2 * max(m_use, m_sup) + 40)

    experts: list[_StreamExpert] = [
        # 1. Pure Sticky-Lattice & Vol-Standardized ARIMA(0,1,0)
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # 2. ARIMA(0,1,1) / IMA(1,1) with & without adaptive drift
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.0, huber_k=0.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.12, huber_k=5.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.04, huber_k=0.0),
        # 3. ARIMA(1,1,1) & ARIMA(1,0,1)
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.0, huber_k=0.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.08, huber_k=5.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=0, D=0, allow_ar=True, drift_alpha=0.05, huber_k=5.0),
        # 4. Online Leaky-SPD RLS AR(p) & ARI(p,1) — 100% out-of-sample conformal residuals!
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3], diff_d=1, lam_rls=0.99, ridge0=0.5),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4, 6], diff_d=1, lam_rls=0.985, ridge0=1.0),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4], diff_d=0, lam_rls=0.99, ridge0=0.5),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4, 6, 8], diff_d=0, lam_rls=0.985, ridge0=1.0),
    ]

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.05, huber_k=5.0, transform="log"),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3], diff_d=1, lam_rls=0.99, ridge0=0.5, transform="log"),
        ])
    elif float(np.min(arr)) >= 0.0:
        experts.append(_StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.0, huber_k=5.0, transform="sqrt"))

    if m_use > 1 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=False, drift_alpha=0.0, huber_k=0.0),
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0),
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=0, D=1, allow_ar=True, drift_alpha=0.04, huber_k=5.0),
            _StreamExpert("sarima_phase", q_rule=q_rule, max_hist=mh, m=m_use),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use, m_use + 1], diff_d=1, lam_rls=0.99, ridge0=1.0),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, m_use], diff_d=0, lam_rls=0.99, ridge0=1.0),
        ])
        if float(np.min(arr)) > 0.0:
            experts.append(_StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0, transform="log"))
    if m_sup > 1 and n >= 2 * m_sup + 4:
        experts.extend([
            _StreamExpert("sarima_phase", q_rule=q_rule, max_hist=mh, m=m_sup),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use if m_use > 1 else 3, m_sup], diff_d=1, lam_rls=0.992, ridge0=1.5),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)



def build_mfles_streaming_engine(
    y: np.ndarray,
    periods_decl: np.ndarray,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure-MFLES (Orthogonal Fourier+Linear-Trend+Huber-ES + Leaky-SPD Diff/Level Fourier) streaming engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)

    p_valid = [int(p) for p in periods_decl if int(p) >= 2 and n >= 2 * int(p) + 4]
    if not p_valid:
        m_det = _detect_season(arr, 1)
        if m_det > 1 and n >= 2 * m_det + 4:
            p_valid = [m_det]
    if p_valid:
        m_sup = _detect_super_season(arr, p_valid[0])
        if m_sup > 1 and m_sup not in p_valid and n >= 2 * m_sup + 4:
            p_valid.append(m_sup)
    per_arr = np.array(p_valid if p_valid else [1], dtype=np.int64)
    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    k_hi = np.array([min(6, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    p_none = np.array([1], dtype=np.int64)
    k_none = np.array([0], dtype=np.int64)
    mh = max(650, 2 * int(np.max(per_arr)) + 40)

    experts: list[_StreamExpert] = [
        # 1. Sticky-Lattice & Vol-Standardized MFLES baseline
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # 2. Unconditionally stable Orthogonal Fourier + Damped Linear Trend + Huber-ES (core MFLES-ES!)
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=False, use_ar=True, huber_k=5.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=True, huber_k=5.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=False, huber_k=0.0),
        # 3. Leaky-SPD Differenced & Level Online Fourier+AR MFLES (zero covariance windup!)
        _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, lam_rls=0.985, ridge0=1.0),
        _StreamExpert("level_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, ar_p=3, lam_rls=0.99, ridge0=1.0),
    ]

    if per_arr[0] >= 2:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=False, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_hi, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[0])),
            _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, lam_rls=0.99, ridge0=1.5),
            _StreamExpert("level_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, ar_p=2, lam_rls=0.99, ridge0=1.5),
        ])
        if len(per_arr) >= 2:
            experts.append(_StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[1])))

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="log"),
            _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, lam_rls=0.99, ridge0=1.5, transform="log"),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


def build_theta_streaming_engine(
    y: np.ndarray,
    m_decl: int,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure Dynamic Optimized Theta (STM/OTM/DSTM/DOTM + seasonal/phase-vol) streaming engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)
    m_use = m_decl if (m_decl > 1 and n >= 2 * m_decl + 4) else _detect_season(arr, 1)
    m_sup = _detect_super_season(arr, m_use)
    if m_sup == m_use or n < 2 * m_sup + 4:
        m_sup = 1
    mh = max(650, 2 * max(m_use, m_sup) + 40)

    experts: list[_StreamExpert] = [
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # Non-seasonal STM / OTM / DSTM / DOTM with & without AR(1) & Huber
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=False, phi=1.0, huber_k=0.0, use_ar=False),
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=1.0, huber_k=0.0, use_ar=True),
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.90, huber_k=5.0, use_ar=True),
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.96, huber_k=0.0, use_ar=True),
    ]

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True, transform="log"),
        ])
    elif float(np.min(arr)) >= 0.0:
        experts.append(_StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True, transform="sqrt"))

    if m_use > 1 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=False, phi=1.0, huber_k=0.0, use_ar=False),
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=1.0, huber_k=0.0, use_ar=True),
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=0.90, huber_k=5.0, use_ar=True),
            _StreamExpert("theta_phase", q_rule=q_rule, max_hist=mh, m=m_use),
        ])
        if float(np.min(arr)) > 0.0:
            experts.extend([
                _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=2, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
                _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True, transform="log"),
            ])
    if m_sup > 1 and n >= 2 * m_sup + 4:
        experts.extend([
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_sup, sea_mode=1, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
            _StreamExpert("theta_phase", q_rule=q_rule, max_hist=mh, m=m_sup),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


def build_tbats_streaming_engine(
    y: np.ndarray,
    periods_decl: np.ndarray,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Build pure Orthogonal Innovation-Form TBATS (Box-Cox + Multi-Seasonal Trigonometric + AR + Damped Trend) streaming engine."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)

    p_valid = [int(p) for p in periods_decl if int(p) >= 2 and n >= 2 * int(p) + 4]
    if not p_valid:
        m_det = _detect_season(arr, 1)
        if m_det > 1 and n >= 2 * m_det + 4:
            p_valid = [m_det]
    if p_valid:
        m_sup = _detect_super_season(arr, p_valid[0])
        if m_sup > 1 and m_sup not in p_valid and n >= 2 * m_sup + 4:
            p_valid.append(m_sup)
    per_arr = np.array(p_valid if p_valid else [1], dtype=np.int64)
    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    k_hi = np.array([min(6, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    p_none = np.array([1], dtype=np.int64)
    k_none = np.array([0], dtype=np.int64)
    mh = max(650, 2 * int(np.max(per_arr)) + 40)

    experts: list[_StreamExpert] = [
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # Non-seasonal BATS (damped trend + AR error + Huber)
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=False, use_ar=True, huber_k=0.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=True, huber_k=5.0),
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=False, huber_k=0.0),
    ]

    if per_arr[0] >= 2:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=False, use_ar=True, huber_k=0.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_hi, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[0])),
        ])
        if len(per_arr) >= 2:
            experts.append(_StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=int(per_arr[1])))

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=False, use_ar=True, huber_k=5.0, transform="log"),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="log"),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="sqrt"),
        ])
    elif float(np.min(arr)) >= 0.0:
        experts.append(_StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="sqrt"))

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)


def build_autoforecast_streaming_engine(
    y: np.ndarray,
    periods_decl: np.ndarray,
    q_rule: str = "split_exact_capped",
    discount: float = 0.85,
    eta: float = 1.5,
) -> _OnlineConformalHedge:
    """Unified multi-family streaming engine combining SARIMA, RLS-AR, Theta, MFLES, and Orthogonal TBATS."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(arr)

    p_valid = [int(p) for p in periods_decl if int(p) >= 2 and n >= 2 * int(p) + 4]
    if not p_valid:
        m_det = _detect_season(arr, 1)
        if m_det > 1 and n >= 2 * m_det + 4:
            p_valid = [m_det]
    if p_valid:
        m_sup = _detect_super_season(arr, p_valid[0])
        if m_sup > 1 and m_sup not in p_valid and n >= 2 * m_sup + 4:
            p_valid.append(m_sup)
    per_arr = np.array(p_valid if p_valid else [1], dtype=np.int64)
    m_use = int(per_arr[0])
    k_lo = np.array([min(3, int(p) // 2) if int(p) >= 2 else 0 for p in per_arr], dtype=np.int64)
    p_none = np.array([1], dtype=np.int64)
    k_none = np.array([0], dtype=np.int64)
    mh = max(650, 2 * int(np.max(per_arr)) + 40)

    experts: list[_StreamExpert] = [
        # 1. Sticky-Lattice & Volatility Random Walk
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=200),
        _StreamExpert("sticky_rw", q_rule=q_rule, max_hist=mh, win=60),
        _StreamExpert("rw_vol", q_rule=q_rule, max_hist=mh, lam_v=0.12),
        # 2. SARIMA + Online RLS-AR/SAR family
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=False, drift_alpha=0.08, huber_k=5.0),
        _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=1, d=1, D=0, allow_ar=True, drift_alpha=0.0, huber_k=0.0),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4], diff_d=1, lam_rls=0.99, ridge0=0.5),
        _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, 3, 4, 6], diff_d=0, lam_rls=0.985, ridge0=1.0),
        # 3. Dynamic Optimized Theta family
        _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=1, sea_mode=0, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
        # 4. Orthogonal TBATS / MFLES-ES + Differenced Fourier family
        _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, use_trend=True, use_ar=True, huber_k=5.0),
        _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, lam_rls=0.985, ridge0=1.0),
        _StreamExpert("level_mfles", q_rule=q_rule, max_hist=mh, periods=p_none, K_arr=k_none, ar_p=3, lam_rls=0.99, ridge0=1.0),
    ]

    if m_use >= 2 and n >= 2 * m_use + 4:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use, d=1, D=1, allow_ar=True, drift_alpha=0.0, huber_k=5.0),
            _StreamExpert("sarima_phase", q_rule=q_rule, max_hist=mh, m=m_use),
            _StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use, m_use + 1], diff_d=1, lam_rls=0.99, ridge0=1.0),
            _StreamExpert("theta_1step", q_rule=q_rule, max_hist=mh, m=m_use, sea_mode=1, dynamic=True, phi=0.92, huber_k=5.0, use_ar=True),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0),
            _StreamExpert("mfles_es_phase", q_rule=q_rule, max_hist=mh, m=m_use),
            _StreamExpert("diff_mfles", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, lam_rls=0.99, ridge0=1.5),
        ])
        if len(per_arr) >= 2:
            experts.append(_StreamExpert("rls_sar", q_rule=q_rule, max_hist=mh, lags=[1, 2, m_use, int(per_arr[1])], diff_d=1, lam_rls=0.992, ridge0=1.5))

    if float(np.min(arr)) > 0.0:
        experts.extend([
            _StreamExpert("sarima", q_rule=q_rule, max_hist=mh, m=m_use if m_use > 1 else 1, d=1, D=1 if m_use > 1 else 0, allow_ar=True, drift_alpha=0.0, huber_k=5.0, transform="log"),
            _StreamExpert("mfles_es", q_rule=q_rule, max_hist=mh, periods=per_arr, K_arr=k_lo, use_trend=True, use_ar=True, huber_k=5.0, transform="log"),
        ])

    if float(np.min(arr)) >= 0.0 and float(np.mean(arr <= 1e-12)) >= 0.08:
        experts.append(_StreamExpert("tsb", q_rule=q_rule, max_hist=mh))

    eng = _OnlineConformalHedge(discount=discount, eta=eta, q_rule=q_rule)
    return eng.fit_experts(arr, experts)
