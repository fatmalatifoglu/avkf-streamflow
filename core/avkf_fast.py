# -*- coding: utf-8 -*-
"""avkf.fit_ml ile ayni olabilirlik ve ayni optimizasyon akisi; Kalman dongusu numba ile.
numba yoksa saf Python'a duser (cok yavas). Ek: sabitlenen parametreler (fix) ile uyum."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        def deco(f): return f
        return deco if not (a and callable(a[0])) else a[0]


@njit(cache=True)
def _nll_core(y, freqs, q_slope, q_env, q_u, R, phi, rho, burn):
    K = freqs.size
    n = 2 + 2 * K + 1
    nt = y.size
    F = np.eye(n)
    F[0, 1] = 1.0
    F[1, 1] = phi
    F[n - 1, n - 1] = rho
    Q = np.zeros((n, n))
    Q[1, 1] = q_slope
    for k in range(K):
        Q[2 + 2 * k, 2 + 2 * k] = q_env[k]
        Q[3 + 2 * k, 3 + 2 * k] = q_env[k]
    Q[n - 1, n - 1] = q_u
    x = np.zeros(n)
    x[0] = y[0]
    P = np.zeros((n, n))
    P[0, 0] = 1.0
    P[1, 1] = 1e-2
    for i in range(2, n):
        P[i, i] = 1e-1
    h = np.zeros(n)
    tot = 0.0
    for t in range(nt):
        if t > 0:
            x = F @ x
            P = F @ P @ F.T + Q
        h[0] = 1.0
        h[n - 1] = 1.0
        for k in range(K):
            th = 2.0 * np.pi * freqs[k] * t
            h[2 + 2 * k] = np.cos(th)
            h[3 + 2 * k] = -np.sin(th)
        Ph = P @ h
        S = h @ Ph + R
        nu = y[t] - h @ x
        Kg = Ph / S
        x = x + Kg * nu
        P = P - np.outer(Kg, h @ P)
        P = 0.5 * (P + P.T)
        if t >= burn:
            tot += -0.5 * (np.log(2.0 * np.pi * S) + nu * nu / S)
    return -tot


def nll(y, freqs, p, burn=60):
    """p: dict q_slope,q_env,q_u,R,phi,rho"""
    return _nll_core(np.ascontiguousarray(y, dtype=np.float64), np.asarray(freqs, float),
                     float(p["q_slope"]), np.broadcast_to(np.asarray(p["q_env"], float), (len(freqs),)).copy(),
                     float(p["q_u"]), float(p["R"]), float(p["phi"]), float(p["rho"]), int(burn))


NAMES = ("q_slope", "q_env", "q_u", "R", "phi", "rho")


def fit_fast(y, freqs, burn=60, fix=None, theta0=None, r_floor=1e-8, verbose=False):
    """fit_ml ile ayni (Nelder-Mead sonra L-BFGS-B). fix: {'R':1e-4, 'q_env':0.0, ...} sabit tutulur.
    r_floor: R icin sert alt sinir (varsayilan, orijinal kodla ayni 1e-8)."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    freqs = np.atleast_1d(np.asarray(freqs, float))
    K = freqs.size
    fix = dict(fix or {})
    var = float(np.var(np.diff(y)))
    th0 = np.concatenate([[np.log(var * 1e-3)], np.full(K, np.log(var * 1e-3)), [np.log(var * 0.3)],
                          [np.log(var * 0.3)], [2.0], [1.5]]) if theta0 is None else np.asarray(theta0, float)

    def unpack(th):
        return (np.exp(th[0]), np.exp(th[1:1 + K]), np.exp(th[1 + K]), np.exp(th[2 + K]),
                1.0 / (1.0 + np.exp(-th[3 + K])), 1.0 / (1.0 + np.exp(-th[4 + K])))

    free = np.ones(th0.size, bool)
    base = th0.copy()
    def lg(v): return np.log(max(v, 1e-300))
    def lo(v): return np.log(v / (1 - v))
    if "q_slope" in fix: free[0] = False; base[0] = lg(fix["q_slope"])
    if "q_env" in fix:
        free[1:1 + K] = False
        base[1:1 + K] = lg(np.broadcast_to(np.asarray(fix["q_env"], float), (K,)).max()) if np.all(np.asarray(fix["q_env"]) > 0) else -700.0
    if "q_u" in fix: free[1 + K] = False; base[1 + K] = lg(fix["q_u"]) if fix["q_u"] > 0 else -700.0
    if "R" in fix: free[2 + K] = False; base[2 + K] = lg(fix["R"])
    if "phi" in fix: free[3 + K] = False; base[3 + K] = lo(fix["phi"])
    if "rho" in fix: free[4 + K] = False; base[4 + K] = lo(fix["rho"])

    def full(z):
        th = base.copy(); th[free] = z; return th

    def f(z):
        q_slope, q_env, q_u, R, phi, rho = unpack(full(z))
        if R < r_floor:
            return 1e12
        return _nll_core(y, freqs, q_slope, q_env, q_u, R, phi, rho, int(burn))

    z0 = base[free].copy() if theta0 is not None else th0[free]
    if z0.size == 0:
        res_x, res_f = z0, f(z0)
    else:
        r1 = minimize(f, z0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4, "adaptive": True})
        r2 = minimize(f, r1.x, method="L-BFGS-B")
        res_x, res_f = r2.x, r2.fun
    q_slope, q_env, q_u, R, phi, rho = unpack(full(res_x))
    if "q_env" in fix and not np.all(np.asarray(fix["q_env"]) > 0): q_env = np.zeros(K)
    if "q_u" in fix and fix["q_u"] <= 0: q_u = 0.0
    out = dict(q_slope=float(q_slope), q_env=np.asarray(q_env), q_u=float(q_u), R=float(R), phi=float(phi),
               rho=float(rho), nll=float(res_f), n=int(y.size - burn))
    if verbose:
        print(f"  ML: q_slope={q_slope:.3e} q_env={np.array2string(q_env, precision=2)} q_u={q_u:.3e} "
              f"R={R:.3e} phi={phi:.3f} rho={rho:.3f} nll={res_f:.1f}")
    return out
