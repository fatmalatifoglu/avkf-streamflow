# -*- coding: utf-8 -*-
"""
Exact BLAS-Accelerated Anisotropic (ARD) Gaussian Process Regressor
(Rasmussen & Williams 2006, Sec. 2.7 & 5.1).

Supports validation-selected prior mean m(x) in {0 (zero-mean), x^T beta_Ridge (linear-mean)}
applied identically across all input representations, with per-feature ARD length-scales
ell_j in [0.6, 250.0] optimized by exact analytical marginal log-likelihood gradients
via O(N^2 d) BLAS GEMM (M @ Z) and LAPACK symmetric Cholesky inversion (dpotri).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV


class ExactARDGPR:
    def __init__(
        self,
        sf2_bounds: tuple[float, float] = (0.02, 15.0),
        ell_bounds: tuple[float, float] = (0.60, 250.0),
        sn2_bounds: tuple[float, float] = (1e-4, 2.0),
        maxiter: int = 30,
        maxfun: int = 45,
        use_linear_mean: bool = False,
        jitter: float = 1e-6,
    ):
        self.sf2_bounds = sf2_bounds
        self.ell_bounds = ell_bounds
        self.sn2_bounds = sn2_bounds
        self.maxiter = maxiter
        self.maxfun = maxfun
        self.use_linear_mean = use_linear_mean
        self.jitter = jitter
        self.lin_: RidgeCV | None = None
        self.X_tr_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.sf2_: float | None = None
        self.ell_: np.ndarray | None = None
        self.sn2_: float | None = None

    @staticmethod
    def _sqdist(Z: np.ndarray) -> np.ndarray:
        zn = np.sum(Z * Z, axis=1)
        D = zn[:, None] + zn[None, :] - 2.0 * (Z @ Z.T)
        np.maximum(D, 0.0, out=D)
        return D

    def _nll_and_grad(self, theta: np.ndarray, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        sf2 = float(np.exp(theta[0]))
        ell = np.exp(theta[1 : 1 + d])
        sn2 = float(np.exp(theta[1 + d]))

        Z = X / ell[None, :]
        D = self._sqdist(Z)
        Kf = sf2 * np.exp(-0.5 * D)
        K = Kf.copy()
        K[np.diag_indices(n)] += sn2 + self.jitter

        try:
            L = cholesky(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros_like(theta)

        alpha = cho_solve((L, True), y, check_finite=False)
        nll = 0.5 * float(y @ alpha) + float(np.sum(np.log(np.diag(L)))) + 0.5 * n * np.log(2.0 * np.pi)

        K_inv, info_lp = dpotri(L, lower=1, overwrite_c=False)
        if info_lp != 0:
            K_inv = cho_solve((L, True), np.eye(n), check_finite=False)
        else:
            iu = np.triu_indices(n, 1)
            K_inv[iu] = K_inv.T[iu]
        W = np.outer(alpha, alpha) - K_inv

        grad = np.empty_like(theta)
        grad[0] = -0.5 * float(np.sum(W * Kf))
        grad[1 + d] = -0.5 * sn2 * float(np.trace(W))

        M = W * Kf
        row_sum = M.sum(axis=1)
        MZ = M @ Z
        grad[1 : 1 + d] = np.sum(Z * MZ, axis=0) - np.sum((Z * Z) * row_sum[:, None], axis=0)
        return nll, grad

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExactARDGPR":
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if self.use_linear_mean:
            X_lin = np.clip(X, -3.5, 3.5)
            self.lin_ = RidgeCV(alphas=(0.1, 1.0, 10.0, 50.0)).fit(X_lin, y)
            y_gp = y - self.lin_.predict(X_lin)
        else:
            self.lin_ = None
            y_gp = y

        n, d = X.shape
        var_y = max(float(np.var(y_gp)), 1e-3)
        sf0 = float(np.clip(0.8 * var_y, self.sf2_bounds[0] * 1.1, self.sf2_bounds[1] * 0.9))
        theta0 = np.concatenate([
            [np.log(sf0)],
            np.full(d, np.log(max(1.0, np.sqrt(d)))),
            [np.log(max(0.05 * var_y, 1e-3))],
        ])
        bounds = (
            [(np.log(self.sf2_bounds[0]), np.log(self.sf2_bounds[1]))]
            + [(np.log(self.ell_bounds[0]), np.log(self.ell_bounds[1]))] * d
            + [(np.log(self.sn2_bounds[0]), np.log(self.sn2_bounds[1]))]
        )
        res = minimize(
            self._nll_and_grad,
            theta0,
            args=(X, y_gp),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.maxiter, "maxfun": self.maxfun, "ftol": 1e-4},
        )
        th = res.x
        self.sf2_ = float(np.exp(th[0]))
        self.ell_ = np.exp(th[1 : 1 + d])
        self.sn2_ = float(np.exp(th[1 + d]))

        Z = X / self.ell_[None, :]
        Kf = self.sf2_ * np.exp(-0.5 * self._sqdist(Z))
        Kf[np.diag_indices(n)] += self.sn2_ + self.jitter
        L = cholesky(Kf, lower=True, check_finite=False)
        self.alpha_ = cho_solve((L, True), y_gp, check_finite=False)
        self.X_tr_ = Z
        return self

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X_new, dtype=np.float64)
        Z_new = X_arr / self.ell_[None, :]
        zn1 = np.sum(Z_new * Z_new, axis=1)
        zn2 = np.sum(self.X_tr_ * self.X_tr_, axis=1)
        D = zn1[:, None] + zn2[None, :] - 2.0 * (Z_new @ self.X_tr_.T)
        np.maximum(D, 0.0, out=D)
        out = (self.sf2_ * np.exp(-0.5 * D)) @ self.alpha_
        if self.lin_ is not None:
            out = out + self.lin_.predict(np.clip(X_arr, -3.5, 3.5))
        return out


def fit_ard_gpr_val_tuned(
    x_tr_s: np.ndarray,
    ytr: np.ndarray,
    x_va_s: np.ndarray,
    yva: np.ndarray,
    ysc,
    base_va: np.ndarray | None = None,
    gpr_n: int = 2000,
    seed: int = 42,
) -> tuple[ExactARDGPR, bool]:
    """
    Selects GP prior mean in {zero-mean, linear-mean} on validation Q-space RMSE (m^3/s),
    then refits ExactARDGPR on (tr + va) — identical protocol across all models.
    """
    rng_p = np.random.default_rng(seed)
    idx_p = rng_p.choice(x_tr_s.shape[0], size=min(1000, x_tr_s.shape[0]), replace=False)
    bva = np.zeros(yva.size) if base_va is None else base_va
    yva_raw = ysc.inverse_transform(yva.reshape(-1, 1)).ravel()
    q_va_obs = np.exp(bva + yva_raw)
    lo_c, hi_c = float(yva_raw.min() - 1.0), float(yva_raw.max() + 1.0)

    best_v = np.inf
    best_lin = False
    for use_lin in (False, True):
        mp = ExactARDGPR(maxiter=18, maxfun=28, use_linear_mean=use_lin).fit(x_tr_s[idx_p], ytr[idx_p])
        p_va_log = np.clip(ysc.inverse_transform(mp.predict(x_va_s).reshape(-1, 1)).ravel(), lo_c, hi_c)
        rv = float(np.sqrt(np.mean((np.exp(bva + p_va_log) - q_va_obs) ** 2)))
        if rv < best_v:
            best_v = rv
            best_lin = use_lin

    xa = np.vstack([x_tr_s, x_va_s])
    ya = np.concatenate([ytr, yva])
    rng = np.random.default_rng(seed)
    idx = rng.choice(xa.shape[0], size=min(gpr_n, xa.shape[0]), replace=False)
    m_final = ExactARDGPR(maxiter=24, maxfun=36, use_linear_mean=best_lin).fit(xa[idx], ya[idx])
    return m_final, best_lin
