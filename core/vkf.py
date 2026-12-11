# -*- coding: utf-8 -*-
"""
Vold-Kalman order filter (2nd generation), Python port of vkf.m (v1.4,
M. van der Seijs) plus an exact real-valued multi-order solver.

Cost functional (Vold & Leuridan 1993):
    J = sum_k r^2 ||A a_k||^2 + ||y - sum_k Re(a_k c_k)||^2
A is the p-th order difference operator (structural equation), c_k the
phasor of order k, r the selectivity set from the -3 dB bandwidth
(Tuma 2005).  The complex form in vkf.m drops the conj(c_i) conj(c_j)
cross terms and multiplies by 2; that is exact only for oscillatory
orders.  For a zero-frequency (trend) order the dropped term is not
oscillatory, so `vkf_real` solves the real normal equations instead and
is used for the lake-level decomposition.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve


def _difference_operator(n_t: int, p: int) -> sparse.csr_matrix:
    coeffs = np.array([(-1) ** k * _binom(p, k) for k in range(p + 1)], dtype=float)
    diags = [np.full(n_t - p, c) for c in coeffs]
    return sparse.diags(diags, offsets=list(range(p + 1)), shape=(n_t - p, n_t)).tocsr()


def _binom(n: int, k: int) -> int:
    from math import comb

    return comb(n, k)


def selectivity(bw, fs: float, p: int):
    """r-vector from -3dB bandwidth bw (Hz), sample rate fs, filter order p.

    Direct transcription of the Q/q/den construction in vkf.m.
    """
    bw = np.atleast_1d(np.asarray(bw, dtype=float))
    phi = np.pi / fs * bw
    s = np.arange(p + 1)
    sgn = (-1.0) ** s
    Q = np.zeros((p + 1, p + 1))
    b = np.zeros(p + 1)
    Q[0, :] = 1.0
    b[0] = 2.0 ** (2 * p - 1)
    for i in range(1, p + 1):
        Q[i, :] = s ** (2 * (i - 1)) * sgn
    q = np.round(np.linalg.solve(Q, b)) * sgn
    num = np.sqrt(2.0) - 1.0
    den = np.zeros_like(bw)
    for qi, qv in enumerate(q):
        den = den + 2.0 * qv * np.cos(qi * phi)
    if np.any(den <= 0):
        raise ValueError("Ill-conditioned B-matrix; selectivity bandwidth is too small.")
    r = np.sqrt(num / den)
    if np.any(r > np.sqrt(1.0 / (2.0 * q[0] * np.finfo(float).eps))):
        raise ValueError("Ill-conditioned B-matrix; selectivity bandwidth is too small.")
    return r


def vkf(y, fs: float, f, p: int = 2, bw=None, multiorder: bool = True):
    """Complex-envelope VKF, same semantics as vkf.m.

    Returns (a, c): complex envelopes and phasors, x = real(a * c).
    """
    y = np.asarray(y, dtype=float).ravel()
    n_t = y.size
    f = np.asarray(f, dtype=float)
    if f.ndim == 1:
        f = f[:, None] if f.size == n_t else f[None, :]
    if f.shape[0] == 1:
        f = np.tile(f, (n_t, 1))
    if f.shape[0] != n_t:
        raise ValueError("f must have 1 or n_t rows")
    n_ord = f.shape[1]
    if bw is None:
        bw = fs / 100.0
    bw = np.atleast_1d(np.asarray(bw, dtype=float))
    if bw.size == 1:
        bw = np.full(n_t, bw[0])

    c = np.exp(2j * np.pi * np.cumsum(f, axis=0) / fs)
    r = selectivity(bw, fs, p)
    A = _difference_operator(n_t, p)
    AR = A @ sparse.diags(r)
    B = (AR.T @ AR + sparse.eye(n_t)).tocsc()

    if multiorder and n_ord > 1:
        nn = n_t * n_ord
        blocks = [[None] * n_ord for _ in range(n_ord)]
        for ki in range(n_ord):
            blocks[ki][ki] = B.astype(complex)
            for kj in range(ki + 1, n_ord):
                cc = np.conj(c[:, ki]) * c[:, kj]
                blocks[ki][kj] = sparse.diags(cc)
                blocks[kj][ki] = sparse.diags(np.conj(cc))
        BB = sparse.bmat(blocks, format="csc")
        cy = np.conj(c).T.reshape(nn) * np.tile(y, n_ord)
        xx = spsolve(BB, cy)
        a = 2.0 * xx.reshape(n_ord, n_t).T
    else:
        a = np.zeros((n_t, n_ord), dtype=complex)
        for ki in range(n_ord):
            a[:, ki] = 2.0 * spsolve(B, np.conj(c[:, ki]) * y)
    return a, c


class VKFReal:
    """Exact real-valued multi-order VKF with a fixed window geometry.

    The normal matrix depends only on (n_t, p, f_k, bw_k) and not on the
    data, so it is factorised once and every window costs one solve.
    Orders with f == 0 are treated as a real trend with a single
    envelope; oscillatory orders have cos/sin envelope pairs.
    """

    def __init__(self, n_t: int, fs: float, freqs, bws, p: int = 2):
        self.n_t = n_t
        self.fs = fs
        self.freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        bws = np.atleast_1d(np.asarray(bws, dtype=float))
        if bws.size == 1:
            bws = np.full(self.freqs.size, bws[0])
        self.bws = bws
        self.p = p
        t = np.arange(n_t)
        A = _difference_operator(n_t, p)
        AtA = (A.T @ A).tocsr()
        D_blocks = []
        S_blocks = []
        self.layout = []
        self.r = []
        for f_k, bw_k in zip(self.freqs, self.bws):
            r = selectivity(bw_k, fs, p)[0]
            self.r.append(r)
            S = (r**2) * AtA
            if f_k == 0.0:
                D_blocks.append(sparse.eye(n_t, format="csr"))
                S_blocks.append(S)
                self.layout.append(("trend", 1))
            else:
                ph = 2.0 * np.pi * f_k * t / fs
                D_blocks.append(sparse.diags(np.cos(ph)))
                D_blocks.append(sparse.diags(-np.sin(ph)))
                S_blocks.append(S)
                S_blocks.append(S)
                self.layout.append(("osc", 2))
        D = sparse.hstack(D_blocks, format="csr")
        N = (D.T @ D + sparse.block_diag(S_blocks)).tocsc()
        self.D = D
        self.Dt = D.T.tocsr()
        self.lu = splu(N)
        self.phases = [
            2.0 * np.pi * f_k * t / fs if f_k != 0.0 else None for f_k in self.freqs
        ]

    def decompose(self, y):
        """Return (components [n_t, K], envelopes list) for one window."""
        y = np.asarray(y, dtype=float).ravel()
        if y.size != self.n_t:
            raise ValueError("window length mismatch")
        z = self.lu.solve(self.Dt @ y)
        comps = np.zeros((self.n_t, self.freqs.size))
        envs = []
        off = 0
        for k, (kind, m) in enumerate(self.layout):
            if kind == "trend":
                a = z[off : off + self.n_t]
                comps[:, k] = a
                envs.append(a.astype(complex))
                off += self.n_t
            else:
                aR = z[off : off + self.n_t]
                aI = z[off + self.n_t : off + 2 * self.n_t]
                ph = self.phases[k]
                comps[:, k] = aR * np.cos(ph) - aI * np.sin(ph)
                envs.append(aR + 1j * aI)
                off += 2 * self.n_t
        return comps, envs

    def extrapolate(self, envs, horizon: int) -> float:
        """Hold each envelope at its last value, advance the phasors."""
        t_h = self.n_t - 1 + horizon
        total = 0.0
        for k, (f_k, a) in enumerate(zip(self.freqs, envs)):
            if f_k == 0.0:
                total += float(np.real(a[-1]))
            else:
                ph = 2.0 * np.pi * f_k * t_h / self.fs
                total += float(a[-1].real * np.cos(ph) - a[-1].imag * np.sin(ph))
        return total


def _demo_check():
    """Reproduce the vkf.m demo and compare both solvers to the truth."""
    fs = 400.0
    T = 5.0
    t = np.arange(0, T, 1 / fs)
    N = t.size
    A1 = np.concatenate([np.linspace(0.5, 1, N // 2), np.linspace(1, 0.5, N - N // 2)])
    f1 = 0.2 * fs - 0.1 * fs * np.cos(np.pi * t / T)
    y1 = A1 * np.cos(2 * np.pi * np.cumsum(f1) / fs)
    f2 = 0.2 * fs * np.ones(N)
    y2 = np.sin(2 * np.pi * np.cumsum(f2) / fs)
    rng = np.random.default_rng(0)
    y = y1 + y2 + 2 * rng.random(N)
    a, c = vkf(y, fs, np.column_stack([f1, f2]), p=2, bw=1.0)
    x = np.real(a * c)
    err1 = np.sqrt(np.mean((x[:, 0] - y1) ** 2)) / np.std(y1)
    err2 = np.sqrt(np.mean((x[:, 1] - y2) ** 2)) / np.std(y2)
    print(f"complex VKF demo: nRMSE order1={err1:.3f} order2={err2:.3f}")
    env_err = np.mean(np.abs(np.abs(a[:, 0]) - A1)[N // 10 : -N // 10])
    print(f"  envelope |a1| mean abs error (interior) = {env_err:.3f}")

    # Real solver with constant frequencies: trend + two tones
    fs = 1.0
    n = 240
    tt = np.arange(n)
    trend = 2.0 + 0.5 * np.sin(2 * np.pi * tt / 200)
    ann = (1 + 0.3 * np.cos(2 * np.pi * tt / 90)) * np.cos(2 * np.pi * tt / 12 + 0.4)
    semi = 0.3 * np.sin(2 * np.pi * tt / 6)
    noise = 0.1 * rng.standard_normal(n)
    yy = trend + ann + semi + noise
    model = VKFReal(n, fs, [0.0, 1 / 12, 1 / 6], [1 / 24, 1 / 48, 1 / 48], p=2)
    comps, envs = model.decompose(yy)
    for name, truth, est in (("trend", trend, comps[:, 0]), ("annual", ann, comps[:, 1]), ("semi", semi, comps[:, 2])):
        e = np.sqrt(np.mean((truth - est)[12:-12] ** 2)) / np.std(truth)
        print(f"real VKF {name:7s} interior nRMSE = {e:.3f}")
    resid = yy - comps.sum(axis=1)
    print(f"real VKF residual std = {np.std(resid):.3f} (noise std 0.1)")


if __name__ == "__main__":
    _demo_check()
