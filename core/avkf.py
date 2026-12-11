# -*- coding: utf-8 -*-
"""
Adaptif Vold-Kalman filtresi: durum-uzayi (1. nesil, ozyinelemeli) bicim.

2. nesil VKF'nin en kucuk kareler maliyeti
    J = sum_k r_k^2 ||A a_k||^2 + ||y - sum_k Re(a_k c_k)||^2
asagidaki durum-uzayi modelinin filtre/duzlestirici cozumune denktir
(r_k^2 = R / q_k):

    egilim      l_{t+1} = l_t + s_t,   s_{t+1} = phi s_t + w_s     (p=2)
    zarf k      a_{t+1} = a_t + w_k          (gercek+sanal, p=1)
    artik       u_{t+1} = rho u_t + w_u       (AR(1))
    gozlem      y_t = l_t + sum_k [aR_k cos(th_k t) - aI_k sin(th_k t)] + u_t + e_t

Adaptasyon (MMAE, Magill 1965): farkli surec gurultusu olceklerine
(= farkli bant genisliklerine) sahip bir filtre bankasi calisir; her
uyenin agirligi yenilik olabilirligiyle, unutma carpani lambda ile
cevrim ici guncellenir.  Birlesik kestirim ve tahmin agirlikli
ortalamadir.  Tum islemler nedenseldir: t anindaki kestirim yalnizca
y_1..y_t kullanir.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class VKFState:
    """Sabit parametreli durum-uzayi VKF (Kalman filtresi)."""

    def __init__(self, freqs, q_env, q_slope, q_u, R, phi=1.0, rho=0.9, fs=1.0):
        self.freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        self.K = self.freqs.size
        self.fs = fs
        self.q_env = np.broadcast_to(np.asarray(q_env, dtype=float), (self.K,)).copy()
        self.q_slope = float(q_slope)
        self.q_u = float(q_u)
        self.R = float(R)
        self.phi = float(phi)
        self.rho = float(rho)
        n = 2 + 2 * self.K + 1
        self.n = n
        F = np.eye(n)
        F[0, 1] = 1.0
        F[1, 1] = self.phi
        F[n - 1, n - 1] = self.rho
        self.F = F
        Q = np.zeros(n)
        Q[1] = self.q_slope
        for k in range(self.K):
            Q[2 + 2 * k] = self.q_env[k]
            Q[3 + 2 * k] = self.q_env[k]
        Q[n - 1] = self.q_u
        self.Q = np.diag(Q)

    def H(self, t: int) -> np.ndarray:
        h = np.zeros(self.n)
        h[0] = 1.0
        for k in range(self.K):
            th = 2.0 * np.pi * self.freqs[k] * t / self.fs
            h[2 + 2 * k] = np.cos(th)
            h[3 + 2 * k] = -np.sin(th)
        h[self.n - 1] = 1.0
        return h

    def init_state(self, y0: float):
        x = np.zeros(self.n)
        x[0] = y0
        P = np.diag(
            [1.0, 1e-2] + [1e-1] * (2 * self.K) + [1e-1]
        )
        return x, P

    def filter(self, y: np.ndarray, horizons=(), store=True):
        """Nedensel filtre.  Donus: dict (x_filt, loglik_t, forecasts, comps)."""
        y = np.asarray(y, dtype=float)
        n_t = y.size
        x, P = self.init_state(y[0])
        F, Q, R = self.F, self.Q, self.R
        x_filt = np.zeros((n_t, self.n)) if store else None
        comps = np.zeros((n_t, self.K + 2)) if store else None
        ll = np.zeros(n_t)
        innov = np.zeros(n_t)
        S_arr = np.zeros(n_t)
        fc = {h: np.zeros(n_t) for h in horizons}
        for t in range(n_t):
            if t > 0:
                x = F @ x
                P = F @ P @ F.T + Q
            h = self.H(t)
            S = float(h @ P @ h) + R
            nu = y[t] - float(h @ x)
            Kg = (P @ h) / S
            x = x + Kg * nu
            P = P - np.outer(Kg, h @ P)
            P = 0.5 * (P + P.T)
            ll[t] = -0.5 * (np.log(2.0 * np.pi * S) + nu * nu / S)
            innov[t] = nu
            S_arr[t] = S
            if store:
                x_filt[t] = x
                comps[t, 0] = x[0]
                for k in range(self.K):
                    th = 2.0 * np.pi * self.freqs[k] * t / self.fs
                    comps[t, 1 + k] = x[2 + 2 * k] * np.cos(th) - x[3 + 2 * k] * np.sin(th)
                comps[t, self.K + 1] = x[self.n - 1]
            for hz in horizons:
                fc[hz][t] = self.predict(x, t, hz)
        return {
            "x_filt": x_filt,
            "comps": comps,
            "loglik_t": ll,
            "innov": innov,
            "S": S_arr,
            "forecasts": fc,
        }

    def predict(self, x: np.ndarray, t: int, horizon: int) -> float:
        xf = x
        for _ in range(horizon):
            xf = self.F @ xf
        return float(self.H(t + horizon) @ xf)


class VKFStateEKF(VKFState):
    """Frekans-adaptif VKF: bilinen harmonikler + frekansi izlenen stokastik dongu.

    Ek durumlar [cR, cI, omega]:
        c_{t+1} = rho_c * Rot(omega_t) c_t + w_c      (Harvey stokastik dongusu)
        omega_{t+1} = omega_t + w_omega                 (anlik frekans, rad/ornek)
        y_t += cR_t
    Gecis omega'da dogrusal olmadigindan genisletilmis Kalman filtresi (EKF)
    kullanilir; Jacobian: d cR'/d omega = -cI', d cI'/d omega = cR'.
    omega [omega_min, omega_max] araligina kirpilir.
    """

    def __init__(self, freqs, q_env, q_slope, q_u, R, phi, rho, q_cyc, rho_cyc, q_omega,
                 omega0, omega_bounds, fs=1.0):
        super().__init__(freqs, q_env, q_slope, q_u, R, phi, rho, fs)
        self.q_cyc = float(q_cyc)
        self.rho_cyc = float(rho_cyc)
        self.q_omega = float(q_omega)
        self.omega0 = float(omega0)
        self.omega_bounds = tuple(omega_bounds)
        nb = self.n  # temel boyut
        self.i_cR, self.i_cI, self.i_om = nb - 1, nb, nb + 1  # u son kalsin
        n = nb + 3
        self.n_base = nb
        self.n = n
        F = np.eye(n)
        F[0, 1] = 1.0
        F[1, 1] = self.phi
        F[n - 1, n - 1] = self.rho
        self.F = F
        Q = np.zeros(n)
        Q[1] = self.q_slope
        for k in range(self.K):
            Q[2 + 2 * k] = self.q_env[k]
            Q[3 + 2 * k] = self.q_env[k]
        Q[self.i_cR] = self.q_cyc
        Q[self.i_cI] = self.q_cyc
        Q[self.i_om] = self.q_omega
        Q[n - 1] = self.q_u
        self.Q = np.diag(Q)

    def H(self, t: int) -> np.ndarray:
        h = np.zeros(self.n)
        h[0] = 1.0
        for k in range(self.K):
            th = 2.0 * np.pi * self.freqs[k] * t / self.fs
            h[2 + 2 * k] = np.cos(th)
            h[3 + 2 * k] = -np.sin(th)
        h[self.i_cR] = 1.0
        h[self.n - 1] = 1.0
        return h

    def init_state(self, y0: float):
        x = np.zeros(self.n)
        x[0] = y0
        x[self.i_om] = self.omega0
        diag = [1.0, 1e-2] + [1e-1] * (2 * self.K) + [1e-1, 1e-1, (0.5 * self.omega0) ** 2, 1e-1]
        return x, np.diag(diag)

    def transition(self, x: np.ndarray):
        """Dogrusal olmayan gecis f(x) ve Jacobian F(x)."""
        xn = self.F @ x
        om = x[self.i_om]
        cR, cI = x[self.i_cR], x[self.i_cI]
        c, s = np.cos(om), np.sin(om)
        cRn = self.rho_cyc * (c * cR - s * cI)
        cIn = self.rho_cyc * (s * cR + c * cI)
        xn[self.i_cR], xn[self.i_cI] = cRn, cIn
        xn[self.i_om] = np.clip(om, *self.omega_bounds)
        J = self.F.copy()
        J[self.i_cR, self.i_cR] = self.rho_cyc * c
        J[self.i_cR, self.i_cI] = -self.rho_cyc * s
        J[self.i_cI, self.i_cR] = self.rho_cyc * s
        J[self.i_cI, self.i_cI] = self.rho_cyc * c
        J[self.i_cR, self.i_om] = -cIn
        J[self.i_cI, self.i_om] = cRn
        return xn, J

    def filter(self, y: np.ndarray, horizons=(), store=True):
        y = np.asarray(y, dtype=float)
        n_t = y.size
        x, P = self.init_state(y[0])
        Q, R = self.Q, self.R
        x_filt = np.zeros((n_t, self.n)) if store else None
        comps = np.zeros((n_t, self.K + 3)) if store else None  # egilim, harmonikler, dongu, artik
        ll = np.zeros(n_t)
        innov = np.zeros(n_t)
        S_arr = np.zeros(n_t)
        om_sd = np.zeros(n_t)
        fc = {h: np.zeros(n_t) for h in horizons}
        for t in range(n_t):
            if t > 0:
                x, J = self.transition(x)
                P = J @ P @ J.T + Q
            h = self.H(t)
            S = float(h @ P @ h) + R
            nu = y[t] - float(h @ x)
            Kg = (P @ h) / S
            x = x + Kg * nu
            x[self.i_om] = np.clip(x[self.i_om], *self.omega_bounds)
            P = P - np.outer(Kg, h @ P)
            P = 0.5 * (P + P.T)
            ll[t] = -0.5 * (np.log(2.0 * np.pi * S) + nu * nu / S)
            innov[t], S_arr[t] = nu, S
            om_sd[t] = np.sqrt(max(P[self.i_om, self.i_om], 0.0))
            if store:
                x_filt[t] = x
                comps[t, 0] = x[0]
                for k in range(self.K):
                    th = 2.0 * np.pi * self.freqs[k] * t / self.fs
                    comps[t, 1 + k] = x[2 + 2 * k] * np.cos(th) - x[3 + 2 * k] * np.sin(th)
                comps[t, self.K + 1] = x[self.i_cR]
                comps[t, self.K + 2] = x[self.n - 1]
            for hz in horizons:
                fc[hz][t] = self.predict(x, t, hz)
        return {"x_filt": x_filt, "comps": comps, "loglik_t": ll, "innov": innov,
                "S": S_arr, "forecasts": fc, "omega_sd": om_sd}

    def predict(self, x: np.ndarray, t: int, horizon: int) -> float:
        xf = x
        for _ in range(horizon):
            xf, _ = self.transition(xf)
        return float(self.H(t + horizon) @ xf)


def _unpack_ekf(theta, K):
    q_slope, q_env, q_u, R, phi, rho = _unpack(theta[: 5 + K], K)
    q_cyc = np.exp(theta[5 + K])
    rho_cyc = 1.0 / (1.0 + np.exp(-theta[6 + K]))
    q_omega = np.exp(theta[7 + K])
    return q_slope, q_env, q_u, R, phi, rho, q_cyc, rho_cyc, q_omega


def fit_ml_ekf(y_train, freqs, base_params: dict, omega0, omega_bounds, burn=24, fs=1.0,
               verbose=False, maxiter=3000):
    """Frekans-adaptif model icin ML; temel parametrelerden baslatilir."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    K = freqs.size
    b = base_params
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    theta0 = np.concatenate([
        [np.log(b["q_slope"])], np.log(np.maximum(np.asarray(b["q_env"]), 1e-20)),
        [np.log(b["q_u"]), np.log(max(b["R"], 1e-10)), logit(b["phi"]), logit(b["rho"])],
        [np.log(1e-5), logit(0.98), np.log(1e-6)],
    ])

    def nll(theta):
        p = _unpack_ekf(theta, K)
        if p[3] < 1e-10:
            return 1e12
        m = VKFStateEKF(freqs, p[1], p[0], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
                        omega0, omega_bounds, fs)
        out = m.filter(y_train, store=False)
        v = -float(np.sum(out["loglik_t"][burn:]))
        return v if np.isfinite(v) else 1e12

    res = minimize(nll, theta0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-4, "adaptive": True})
    p = _unpack_ekf(res.x, K)
    params = dict(q_slope=p[0], q_env=p[1], q_u=p[2], R=p[3], phi=p[4], rho=p[5],
                  q_cyc=p[6], rho_cyc=p[7], q_omega=p[8], omega0=float(omega0),
                  omega_bounds=tuple(float(v) for v in omega_bounds),
                  nll=float(res.fun), n=int(y_train.size - burn))
    if verbose:
        print(f"  ML-EKF: q_slope={p[0]:.3e} q_env={np.array2string(p[1], precision=2)} q_u={p[2]:.3e} "
              f"R={p[3]:.3e} phi={p[4]:.3f} rho={p[5]:.3f} | q_cyc={p[6]:.3e} rho_cyc={p[7]:.4f} "
              f"q_omega={p[8]:.3e} nll={res.fun:.1f}")
    return params


def make_ekf(freqs, p: dict, fs=1.0, trend_scale=1.0, env_scale=1.0, cyc_scale=1.0):
    return VKFStateEKF(freqs, np.asarray(p["q_env"]) * env_scale, p["q_slope"] * trend_scale,
                       p["q_u"], p["R"], p["phi"], p["rho"], p["q_cyc"] * cyc_scale, p["rho_cyc"],
                       p["q_omega"], p["omega0"], p["omega_bounds"], fs)


def _unpack(theta, K):
    q_slope = np.exp(theta[0])
    q_env = np.exp(theta[1 : 1 + K])
    q_u = np.exp(theta[1 + K])
    R = np.exp(theta[2 + K])
    phi = 1.0 / (1.0 + np.exp(-theta[3 + K]))
    rho = 1.0 / (1.0 + np.exp(-theta[4 + K]))
    return q_slope, q_env, q_u, R, phi, rho


def fit_ml(y_train: np.ndarray, freqs, burn: int = 24, fs: float = 1.0, verbose=False):
    """Egitim serisinde maksimum olabilirlik ile gurultu parametreleri."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    K = freqs.size
    var = float(np.var(np.diff(y_train)))
    theta0 = np.concatenate(
        [
            [np.log(var * 1e-3)],
            np.full(K, np.log(var * 1e-3)),
            [np.log(var * 0.3)],
            [np.log(var * 0.3)],
            [2.0],   # phi ~ 0.88
            [1.5],   # rho ~ 0.82
        ]
    )

    def nll(theta):
        q_slope, q_env, q_u, R, phi, rho = _unpack(theta, K)
        if R < 1e-8:
            return 1e12
        m = VKFState(freqs, q_env, q_slope, q_u, R, phi, rho, fs)
        out = m.filter(y_train, store=False)
        return -float(np.sum(out["loglik_t"][burn:]))

    res = minimize(nll, theta0, method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4, "adaptive": True})
    res = minimize(nll, res.x, method="L-BFGS-B")
    q_slope, q_env, q_u, R, phi, rho = _unpack(res.x, K)
    params = dict(q_slope=q_slope, q_env=q_env, q_u=q_u, R=R, phi=phi, rho=rho,
                  nll=float(res.fun), n=int(y_train.size - burn))
    if verbose:
        print(f"  ML: q_slope={q_slope:.3e} q_env={np.array2string(q_env, precision=2)} "
              f"q_u={q_u:.3e} R={R:.3e} phi={phi:.3f} rho={rho:.3f} nll={res.fun:.1f}")
    return params


def equivalent_bandwidth(q: float, R: float, p: int, fs: float = 1.0) -> float:
    """VKF r^2 = R/q -> Tuma -3dB bant genisligi (Hz), p=1 veya 2, sayisal."""
    from vkf import selectivity

    r_target = np.sqrt(R / q)
    bws = np.logspace(-4, np.log10(0.5 * fs), 4000)
    rs = []
    for bw in bws:
        try:
            rs.append(selectivity(bw, fs, p)[0])
        except ValueError:
            rs.append(np.inf)
    rs = np.array(rs)
    i = int(np.argmin(np.abs(np.log(rs) - np.log(r_target))))
    return float(bws[i])


class AdaptiveVKF:
    """MMAE filtre bankasi: surec gurultusu olcekleri uzerinde adaptasyon."""

    def __init__(self, freqs, base: dict, trend_scales, env_scales, lam: float = 0.9,
                 fs: float = 1.0, w_floor: float = 1e-4, make_member=None):
        self.freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        self.base = base
        self.lam = lam
        self.w_floor = w_floor
        self.members = []
        self.labels = []
        if make_member is None:
            def make_member(gt, ge):
                return VKFState(self.freqs, q_env=base["q_env"] * ge, q_slope=base["q_slope"] * gt,
                                q_u=base["q_u"], R=base["R"], phi=base["phi"], rho=base["rho"], fs=fs)
        for gt in trend_scales:
            for ge in env_scales:
                self.members.append(make_member(gt, ge))
                self.labels.append((gt, ge))
        self.M = len(self.members)

    def run(self, y: np.ndarray, horizons=(1, 3, 6)):
        outs = [m.filter(y, horizons=horizons) for m in self.members]
        n_t = y.size
        logw = np.full(self.M, -np.log(self.M))
        W = np.zeros((n_t, self.M))
        ll = np.stack([o["loglik_t"] for o in outs], axis=1)  # [n_t, M]
        for t in range(n_t):
            logw = self.lam * logw + ll[t]
            logw -= np.max(logw)
            w = np.exp(logw)
            w /= w.sum()
            w = np.maximum(w, self.w_floor)
            w /= w.sum()
            logw = np.log(w)
            W[t] = w
        comps = sum(W[:, j, None] * outs[j]["comps"] for j in range(self.M))
        fc = {
            h: sum(W[:, j] * outs[j]["forecasts"][h] for j in range(self.M))
            for h in horizons
        }
        return {"weights": W, "comps": comps, "forecasts": fc, "members": outs}
