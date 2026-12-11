# -*- coding: utf-8 -*-
"""
Robust Multi-Scale Causal Adaptive Vold-Kalman Filter (R-AVKF / C-AVKF)
and fast leakage-free benchmark decompositions for daily streamflow forecasting.

Key mathematical properties:
  1. Single-level causal Vold-Kalman state-space filter with Tuma (2005) selectivity
     q_0 = (sigma_0 * pi / tau_level)^2 and harmonic envelope selectivities
     q_k = (sigma_0 * pi / tau_env)^2 (k = 1..K, f_k = k/365.25), paired with a
     stationary AR(2) stormflow state (u_t, u_{t-1}) and non-zero observation noise R.
  2. Multi-scale causal storage bank: pairing a slow baseflow filter (tau_base ~ 60 d)
     with an intermediate soil-wetness filter (tau_soil ~ 15 d) yields orthogonal
     catchment wetness m_t = l^(15)_t - l^(60)_t without observation-equation collinearity.
  3. Online asymmetric storm-innovation routing (heavy-tailed scale mixture): positive
     rising-limb impulses (z_t > c_pos) inflate fast stormflow variance online, routing
     flood spikes into quickflow rather than contaminating baseflow or seasonal envelopes.
  4. Exact additive completeness: y_t == l_t + m_t + S_t + q_t identically for every t.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from vkf import VKFReal


DEFAULT_HARMONICS = (1.0 / 365.25, 2.0 / 365.25, 3.0 / 365.25, 4.0 / 365.25)


@dataclass
class RAVKFParams:
    freqs: tuple[float, ...] = DEFAULT_HARMONICS
    tau_base: float = 60.0        # slow baseflow selectivity timescale (days)
    tau_soil: float = 15.0        # intermediate soil-wetness timescale (days)
    tau_env: float = 365.25       # harmonic envelope adaptation timescale (days)
    c_pos: float = 1.5            # rising-limb storm innovation threshold (std units)
    c_neg: float = 3.0            # recession innovation threshold (std units)
    kappa_pos: float = 4.0        # storm quickflow variance inflation factor
    kappa_neg: float = 2.0
    obs_noise_frac: float = 0.05  # R / q_u0 floor (prevents R -> 0 degeneracy)


def _single_scale_vkf(
    y: np.ndarray,
    val_start: int,
    freqs: np.ndarray,
    tau_level: float,
    tau_env: float,
    c_pos: float,
    c_neg: float,
    kappa_pos: float,
    kappa_neg: float,
    obs_noise_frac: float,
    horizons: Sequence[int],
    fs: float = 1.0,
) -> dict:
    """Strictly causal single-scale robust Vold-Kalman state-space filter."""
    n_t = y.size
    K = int(freqs.size)
    n_tr = int(val_start)
    t_tr = np.arange(n_tr, dtype=float)

    cols = [np.ones(n_tr)]
    for f in freqs:
        th = 2.0 * np.pi * f * t_tr / fs
        cols.extend([np.cos(th), -np.sin(th)])
    B_tr = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(B_tr, y[:n_tr], rcond=None)
    resid_tr = y[:n_tr] - B_tr @ beta

    lam_l = 1.0 - 1.0 / max(tau_level, 3.0)
    l_init = np.empty(n_tr)
    l_init[0] = resid_tr[0]
    for i in range(1, n_tr):
        l_init[i] = lam_l * l_init[i - 1] + (1.0 - lam_l) * resid_tr[i]
    u_tr = resid_tr - l_init

    Ulag = np.column_stack([u_tr[1:-1], u_tr[:-2]])
    phi, *_ = np.linalg.lstsq(Ulag, u_tr[2:], rcond=None)
    if abs(phi[1]) >= 0.96 or (phi[0] + phi[1]) >= 0.985 or (phi[1] - phi[0]) >= 0.985:
        phi = np.array([0.82, -0.06], dtype=float)

    e_u = u_tr[2:] - Ulag @ phi
    sig0 = float(1.4826 * np.median(np.abs(e_u - np.median(e_u))))
    sig0 = max(sig0, 1e-3)

    q_u0 = sig0**2
    R = max(obs_noise_frac * q_u0, 1e-6)
    q_l = (sig0 * np.pi / tau_level) ** 2
    q_env = (sig0 * np.pi / tau_env) ** 2

    # State: [l_t, aR_1, aI_1, ..., aR_K, aI_K, u_t, u_{t-1}]
    dim = 1 + 2 * K + 2
    i_u = 1 + 2 * K
    F = np.eye(dim)
    F[i_u, i_u] = phi[0]
    F[i_u, i_u + 1] = phi[1]
    F[i_u + 1, i_u] = 1.0
    F[i_u + 1, i_u + 1] = 0.0

    Q_diag = np.zeros(dim)
    Q_diag[0] = q_l
    Q_diag[1 : 1 + 2 * K] = q_env
    Q_diag[i_u] = q_u0
    diag_idx = np.diag_indices(dim)

    x = np.zeros(dim)
    x[0] = beta[0] + l_init[0]
    x[1 : 1 + 2 * K] = beta[1:]
    P = np.diag([0.1] + [0.02] * (2 * K) + [q_u0 * 4.0, q_u0 * 4.0])

    t_idx = np.arange(n_t, dtype=float)
    ang = 2.0 * np.pi * np.outer(t_idx, freqs) / fs
    C = np.cos(ang)
    S_sin = -np.sin(ang)

    level = np.zeros(n_t)
    harm = np.zeros((n_t, K))
    env_amp = np.zeros((n_t, K))
    env_phase = np.zeros((n_t, K))
    u_state = np.zeros(n_t)
    innov = np.zeros(n_t)
    storm_scale = np.ones(n_t)

    Fh_map = {h: np.linalg.matrix_power(F, h) for h in horizons}
    fc_ss = {h: np.zeros(n_t) for h in horizons}
    fc_seas = {h: np.zeros(n_t) for h in horizons}
    fc_slow = {h: np.zeros(n_t) for h in horizons}

    h_vec = np.zeros(dim)
    h_vec[0] = 1.0
    h_vec[i_u] = 1.0

    for t in range(n_t):
        if t > 0:
            x = F @ x
            P = F @ P @ F.T
            P[diag_idx] += Q_diag

        h_vec[1 : 1 + 2 * K : 2] = C[t]
        h_vec[2 : 1 + 2 * K : 2] = S_sin[t]

        nu = y[t] - float(h_vec @ x)
        S0 = float(h_vec @ P @ h_vec) + R
        z = nu / np.sqrt(S0)

        lam = 1.0
        if z > c_pos:
            lam = 1.0 + kappa_pos * ((z / c_pos) ** 2 - 1.0)
            P[i_u, i_u] += (lam - 1.0) * q_u0
            S0 = float(h_vec @ P @ h_vec) + R
        elif z < -c_neg:
            lam = 1.0 + kappa_neg * ((abs(z) / c_neg) ** 2 - 1.0)
            P[i_u, i_u] += (lam - 1.0) * q_u0
            S0 = float(h_vec @ P @ h_vec) + R

        Kg = (P @ h_vec) / S0
        x = x + Kg * nu
        P = P - np.outer(Kg, h_vec @ P)
        P = 0.5 * (P + P.T)

        level[t] = x[0]
        aR = x[1 : 1 + 2 * K : 2]
        aI = x[2 : 1 + 2 * K : 2]
        harm[t] = aR * C[t] + aI * S_sin[t]
        env_amp[t] = np.hypot(aR, aI)
        env_phase[t] = np.arctan2(aI, aR)
        u_state[t] = x[i_u]
        innov[t] = nu
        storm_scale[t] = lam

        for hz, Fh in Fh_map.items():
            xh = Fh @ x
            th_h = 2.0 * np.pi * freqs * (t + hz) / fs
            sh = float(np.sum(xh[1 : 1 + 2 * K : 2] * np.cos(th_h) - xh[2 : 1 + 2 * K : 2] * np.sin(th_h)))
            fc_seas[hz][t] = sh
            fc_slow[hz][t] = float(xh[0]) + sh
            fc_ss[hz][t] = float(xh[0]) + sh + float(xh[i_u])

    return {
        "level": level,
        "harm": harm,
        "env_amp": env_amp,
        "env_phase": env_phase,
        "u_state": u_state,
        "innov": innov,
        "storm_scale": storm_scale,
        "fc_ss": fc_ss,
        "fc_seas": fc_seas,
        "fc_slow": fc_slow,
        "sigma0": sig0,
        "R": R,
        "q_l": q_l,
        "q_env": q_env,
        "phi_ar2": phi.tolist(),
    }


class RobustCausalAVKF:
    """Two-scale causal Vold-Kalman filter bank (baseflow tau_base + soil wetness tau_soil)."""

    def __init__(self, params: RAVKFParams | None = None, fs: float = 1.0):
        self.p = params or RAVKFParams()
        self.freqs = np.asarray(self.p.freqs, dtype=float)
        self.K = int(self.freqs.size)
        self.fs = float(fs)
        self._val_start: int | None = None

    def fit_training(self, y_train: np.ndarray) -> "RobustCausalAVKF":
        self._val_start = int(np.asarray(y_train).size)
        return self

    def filter(self, y: np.ndarray, horizons: Sequence[int] = (1, 3, 7)) -> dict:
        if self._val_start is None:
            raise RuntimeError("Call fit_training(y_train) before filter(y).")
        y = np.asarray(y, dtype=float)
        p = self.p
        r_base = _single_scale_vkf(
            y, self._val_start, self.freqs, p.tau_base, p.tau_env,
            p.c_pos, p.c_neg, p.kappa_pos, p.kappa_neg, p.obs_noise_frac, horizons, self.fs
        )
        r_soil = _single_scale_vkf(
            y, self._val_start, self.freqs, p.tau_soil, p.tau_env,
            p.c_pos, p.c_neg, p.kappa_pos, p.kappa_neg, p.obs_noise_frac, horizons, self.fs
        )
        level = r_base["level"]
        soil = r_soil["level"] - level  # band-pass 15-to-60 day catchment wetness!
        harm = r_base["harm"]
        seas_total = harm.sum(axis=1)
        quick_base = y - level - seas_total        # total anomaly above slow baseflow + seasonal
        quick_fast = y - r_soil["level"] - seas_total  # exact fast stormflow: level + soil + seas + quick_fast == y!

        bands4 = np.column_stack([
            level + soil,
            harm[:, 0],
            harm[:, 1:].sum(axis=1) if self.K > 1 else np.zeros(y.size),
            quick_fast,
        ])
        return {
            "level": level,
            "soil": soil,
            "harm": harm,
            "seas": seas_total,
            "quick": quick_fast,
            "quick_base": quick_base,
            "u_state": r_base["u_state"],
            "env_amp": r_base["env_amp"],
            "env_phase": r_base["env_phase"],
            "innov": r_base["innov"],
            "storm_scale": r_base["storm_scale"],
            "bands4": bands4,
            "fc_ss": r_base["fc_ss"],
            "fc_seas": r_base["fc_seas"],
            "fc_slow": r_base["fc_slow"],
            "params": {
                "tau_base": p.tau_base,
                "tau_soil": p.tau_soil,
                "tau_env": p.tau_env,
                "c_pos": p.c_pos,
                "sigma0": r_base["sigma0"],
                "R": r_base["R"],
                "q_l": r_base["q_l"],
                "q_env": r_base["q_env"],
                "phi_ar2": r_base["phi_ar2"],
            },
        }


def build_cavkf_state_features(y: np.ndarray, run: dict, origins: np.ndarray) -> np.ndarray:
    """
    Compact 13-feature causal Markov state summary at each forecast origin t (uses <= t only).
    Identical to the verified multi-scale prototype (zero AVKF-SS extra input).
    """
    lvl = run["level"]
    soil = run["soil"]
    seas = run["seas"]
    qb = run["quick_base"]
    amp1 = run["env_amp"][:, 0]
    dy1 = np.diff(y, prepend=y[0])

    t = np.asarray(origins, dtype=int)
    return np.column_stack([
        y[t],                                # exact current log-discharge
        qb[t],                               # stormflow + wetness anomaly above slow baseflow+seasonal
        qb[t - 1],
        qb[t - 2],
        qb[t - 6],
        qb[t - 13],
        lvl[t],                              # slow baseflow/storage state
        lvl[t] - lvl[np.maximum(t - 30, 0)], # 30-day storage trend
        soil[t],                             # 15-to-60 day soil-wetness state
        seas[t],                             # current adaptive seasonal value
        seas[t] - seas[np.maximum(t - 7, 0)],# seasonal quadrature slope
        amp1[t],                             # instantaneous annual envelope amplitude
        dy1[t],                              # rising vs recession rate
    ])


def select_ravkf_on_val(
    y: np.ndarray,
    val_start: int,
    test_start: int,
    origins: np.ndarray,
    horizons: Sequence[int] = (1, 3, 7),
    grid: Sequence[tuple[float, float, float]] = (
        (60.0, 365.25 * 0.85, 1.5),
        (60.0, 365.25 * 1.25, 1.5),
        (75.0, 365.25 * 1.50, 1.5),
    ),
) -> tuple[RobustCausalAVKF, dict]:
    """Selects (tau_base, tau_env, c_pos) on the validation split ONLY (< 1.2 s)."""
    from sklearn.linear_model import Ridge

    best_score = np.inf
    best_model = None
    best_run = None
    for tau_b, tau_e, c_p in grid:
        par = RAVKFParams(tau_base=tau_b, tau_soil=15.0, tau_env=tau_e, c_pos=c_p)
        mdl = RobustCausalAVKF(par).fit_training(y[:val_start])
        run = mdl.filter(y, horizons=horizons)
        X = build_cavkf_state_features(y, run, origins)
        scores = []
        for h in horizons:
            tgt = origins + h
            tr_m = tgt < val_start
            va_m = (tgt >= val_start) & (tgt < test_start)
            # Evaluate both gamma=0 (seasonal-only base) and gamma=1 (baseflow+seasonal) on val
            best_h = np.inf
            for gam in (0.0, 1.0):
                base_h = gam * run["level"][origins] + run["fc_seas"][h][origins]
                reg = Ridge(alpha=10.0).fit(X[tr_m], (y[tgt] - base_h)[tr_m])
                pred_va = base_h[va_m] + reg.predict(X[va_m])
                rmse_va = float(np.sqrt(np.mean((pred_va - y[tgt[va_m]]) ** 2)))
                if rmse_va < best_h:
                    best_h = rmse_va
            scores.append(best_h)
        sc = float(np.mean(scores))
        if sc < best_score:
            best_score = sc
            best_model = mdl
            best_run = run
    return best_model, best_run


def causal_harmonic_regression(
    y: np.ndarray,
    val_start: int,
    freqs: Sequence[float] = DEFAULT_HARMONICS,
    horizons: Sequence[int] = (1, 3, 7),
) -> dict:
    """Static OLS harmonic regression fitted on training only."""
    n_t = y.size
    t = np.arange(n_t, dtype=float)
    cols = [np.ones(n_t)]
    for f in freqs:
        th = 2.0 * np.pi * f * t
        cols.extend([np.cos(th), -np.sin(th)])
    B = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(B[:val_start], y[:val_start], rcond=None)
    clim = B @ beta
    anom = y - clim
    fc_clim = {}
    for h in horizons:
        th_cols = [np.ones(n_t)]
        for f in freqs:
            th = 2.0 * np.pi * f * (t + h)
            th_cols.extend([np.cos(th), -np.sin(th)])
        fc_clim[h] = np.column_stack(th_cols) @ beta
    return {"clim": clim, "anom": anom, "fc_clim": fc_clim, "beta": beta}


class FastWindowedVKF:
    """Exact O(N) matrix-operator evaluation of two-sided windowed VKFReal(W, ...)."""

    def __init__(
        self,
        W: int = 1096,
        freqs: Sequence[float] = (0.0, 1.0 / 365.25, 2.0 / 365.25),
        bws: Sequence[float] = (1.0 / 30.0, 1.0 / 730.0, 1.0 / 730.0),
        lags: Sequence[int] = (1, 2, 3, 7, 14),
        p: int = 2,
    ):
        t0 = time.time()
        vkf = VKFReal(W, 1.0, freqs, bws, p=p)
        self.W = W
        self.lags = tuple(lags)
        rows = []
        n_z = vkf.D.shape[1]
        for lag in self.lags:
            idx = W - lag
            sum_vec = np.zeros(W)
            off = 0
            for k, (kind, _) in enumerate(vkf.layout):
                rhs = np.zeros(n_z)
                if kind == "trend":
                    rhs[off + idx] = 1.0
                    off += W
                else:
                    ph = vkf.phases[k][idx]
                    rhs[off + idx] = np.cos(ph)
                    rhs[off + W + idx] = -np.sin(ph)
                    off += 2 * W
                w_row = vkf.D @ vkf.lu.solve(rhs)
                rows.append(w_row)
                sum_vec += w_row
            res_row = -sum_vec
            res_row[idx] += 1.0
            rows.append(res_row)
        self.K_lags = np.vstack(rows)
        self.build_sec = time.time() - t0

    def transform_origins(self, y: np.ndarray, origins: np.ndarray) -> np.ndarray:
        win = sliding_window_view(np.asarray(y, dtype=float), self.W)
        idx = np.asarray(origins, dtype=int) - self.W + 1
        return win[idx] @ self.K_lags.T
