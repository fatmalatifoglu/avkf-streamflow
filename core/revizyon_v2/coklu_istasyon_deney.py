# -*- coding: utf-8 -*-
"""
5-Catchment Leakage-Free Revision Benchmark for C-AVKF / R-AVKF:
  Stations:
    01554000 Susquehanna at Sunbury, PA      (mixed / slightly regulated)
    06191500 Yellowstone at Corwin Springs   (snowmelt, natural)
    13317000 Salmon at White Bird, ID        (western snowmelt, natural)
    06934500 Missouri at Hermann, MO         (regulated mainstem)
    02177000 Chattooga near Clayton, GA      (rain-dominated, flashy, natural)

  Decompositions / Baselines (NO AVKF-SS extra input anywhere — unconfounded!):
    Persistence, RAVKF-SS (direct state-space),
    Raw, HarmReg (causal harmonic regression), EMD, VMD, VKF (val-tuned windowed),
    RAVKF-20lag (strict 20-lag ablation), C-AVKF (proposed compact Markov + anomaly),
    C-AVKF-Peak (flow-weighted + smearing-corrected peak variant for ANN & SVR).

  Outputs (revizyon_v2/sonuclar/):
    tablo_5istasyon_metrik.csv / .txt
    tablo_dm_coklu.csv            (with BH-FDR q-values and Holm-Bonferroni p-values)
    tablo_calisma_suresi.csv      (computational cost & complexity)
    tablo_pik_wilson.csv          (event POD/CSI/FAR + 95% Wilson score CIs)
    tablo_hassasiyet_sunbury.csv  (SVR grid & GPR N sensitivity)
    istasyon_{site}.npz           (all test forecasts & RAVKF trajectories for plotting)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "akim_gunluk"))
sys.path.insert(0, str(HERE))

import akim_tahmin as A  # noqa: E402
from ard_gpr import ExactARDGPR, fit_ard_gpr_val_tuned  # noqa: E402
from ravkf import (  # noqa: E402
    FastWindowedVKF,
    build_cavkf_state_features,
    causal_harmonic_regression,
    select_ravkf_on_val,
)

CACHE = HERE / "cache"
OUT = HERE / "sonuclar"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

STATIONS = [
    ("01554000", "Susquehanna at Sunbury, PA", "Mixed / slightly regulated"),
    ("06191500", "Yellowstone at Corwin Springs, MT", "Snowmelt, natural"),
    ("13317000", "Salmon at White Bird, ID", "Western snowmelt, natural"),
    ("06934500", "Missouri at Hermann, MO", "Regulated mainstem"),
    ("02177000", "Chattooga near Clayton, GA", "Rain-dominated, flashy"),
]

HORIZONS = (1, 3, 7)
LAGS = (1, 2, 3, 7, 14)
W = 1096
TRAIN_STRIDE = 4
MAX_TRAIN_YEARS = 45  # post-1968 consistent modern training window for new stations
GPR_N = 2000

# Expanded SVR hyperparameter grid including kernel width gamma
SVR_GRID_WIDE = (
    {"C": 1.0, "gamma": "scale", "epsilon": 0.03},
    {"C": 3.0, "gamma": "scale", "epsilon": 0.05},
    {"C": 10.0, "gamma": "scale", "epsilon": 0.05},
    {"C": 2.0, "gamma": 0.03, "epsilon": 0.04},
    {"C": 5.0, "gamma": 0.02, "epsilon": 0.05},
)

# Windowed VKF candidate bandwidth sets for validation tuning
VKF_BW_CANDIDATES = {
    "narrow": (1.0 / 60.0, 1.0 / 1095.0, 1.0 / 1095.0),
    "medium": (1.0 / 30.0, 1.0 / 730.0, 1.0 / 730.0),
    "wide": (1.0 / 15.0, 1.0 / 365.25, 1.0 / 365.25),
}

DECOMPS_MAIN = ("Raw", "HarmReg", "EMD", "VMD", "VKF", "RAVKF-20lag", "C-AVKF")
LEARNERS = ("ANN", "SVR", "GPR")


# ========================================================= istatistik ====
def wilson_ci(hits: int, total: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Wilson (1927) score interval for binomial proportion p = hits / total."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total))
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni FWER adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * (m - np.arange(m))
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(adj)
    out[order] = adj
    return out


def full_metrics(obs: np.ndarray, pred: np.ndarray, q95_thresh: float) -> dict:
    m = A.metrics(obs, pred)
    obs_hi = obs >= q95_thresh
    pred_hi = pred >= q95_thresh
    hits = int(np.sum(obs_hi & pred_hi))
    misses = int(np.sum(obs_hi & (~pred_hi)))
    fa = int(np.sum((~obs_hi) & pred_hi))
    pod, pod_lo, pod_hi = wilson_ci(hits, hits + misses)
    csi_den = hits + misses + fa
    csi, csi_lo, csi_hi = wilson_ci(hits, csi_den)
    far = float(fa / (hits + fa)) if (hits + fa) > 0 else 0.0
    m.update(
        POD=pod,
        POD_lo95=pod_lo,
        POD_hi95=pod_hi,
        CSI=csi,
        CSI_lo95=csi_lo,
        CSI_hi95=csi_hi,
        FAR=far,
        n_flood_days=int(hits + misses),
    )
    return m


# ===================================================== ayristirma ========
def _vmd_one(y: np.ndarray, t: int) -> np.ndarray:
    from vmdpy import VMD

    w = y[t - W + 1 : t + 1]
    u, _, omega = VMD(w - w.mean(), 2000.0, 0.0, 4, 0, 1, 1e-6)
    u = u.T[: w.size]
    if u.shape[0] < w.size:
        u = np.vstack([u, np.repeat(u[-1:], w.size - u.shape[0], axis=0)])
    u = u[:, np.argsort(omega[-1])]
    resid = w - u.sum(axis=1)
    bands = np.column_stack([u, resid])
    return np.concatenate([bands[-lag, :] for lag in LAGS])


def _emd_one(y: np.ndarray, t: int) -> np.ndarray:
    from PyEMD import EMD

    w = y[t - W + 1 : t + 1]
    imfs = EMD(spline_kind="cubic").emd(w, max_imf=-1)
    out = np.zeros((w.size, 4))
    for i in range(min(imfs.shape[0], 3)):
        out[:, i] = imfs[i]
    out[:, 3] = w - out[:, :3].sum(axis=1)
    return np.concatenate([out[-lag, :] for lag in LAGS])


def get_station_features(
    site: str, y: np.ndarray, dates: np.ndarray, val_start: int, test_start: int,
    measure_runtime: bool = True,
):
    """Computes or loads cached windowed features + fast causal features & records runtimes."""
    max_h = max(HORIZONS)
    # Reuse exact Sunbury cache if available!
    sunbury_cache = ROOT / "akim_gunluk" / "sonuclar" / "ozellikler.npz"
    if site == "01554000" and sunbury_cache.exists():
        z0 = np.load(sunbury_cache, allow_pickle=True)
        origins = z0["origins"]
        feat_raw = z0["feat_ham"]
        feat_emd = z0["feat_EMD"]
        feat_vmd = z0["feat_VMD"]
        if measure_runtime:
            t_e0 = time.time()
            Parallel(n_jobs=-1)(delayed(_emd_one)(y, int(t)) for t in origins[:128])
            rt_emd = (time.time() - t_e0) * (origins.size / 128.0)
            t_v0 = time.time()
            Parallel(n_jobs=-1)(delayed(_vmd_one)(y, int(t)) for t in origins[:128])
            rt_vmd = (time.time() - t_v0) * (origins.size / 128.0)
        else:
            rt_emd, rt_vmd = 0.0, 0.0
    else:
        min_origin = max(W - 1, val_start - int(365.25 * MAX_TRAIN_YEARS))
        all_o = np.arange(min_origin, y.size - max_h)
        tr_o = all_o[all_o + max_h < val_start][::TRAIN_STRIDE]
        rest = all_o[all_o + 1 >= val_start]
        origins = np.concatenate([tr_o, rest])

        cfile = CACHE / f"windowed_{site}.npz"
        if cfile.exists():
            zc = np.load(cfile)
            if np.array_equal(zc["origins"], origins):
                feat_raw = zc["feat_raw"]
                feat_emd = zc["feat_emd"]
                feat_vmd = zc["feat_vmd"]
                rt_emd = float(zc["rt_emd"])
                rt_vmd = float(zc["rt_vmd"])
            else:
                cfile = None
        if cfile is None or not Path(cfile).exists():
            feat_raw = np.vstack([[y[t - lag + 1] for lag in LAGS] for t in origins])
            t0 = time.time()
            rows_e = Parallel(n_jobs=-1, batch_size=64)(delayed(_emd_one)(y, int(t)) for t in origins)
            feat_emd = np.vstack(rows_e)
            rt_emd = time.time() - t0
            print(f"    [{site}] EMD {feat_emd.shape} in {rt_emd:.1f}s", flush=True)

            t0 = time.time()
            rows_v = Parallel(n_jobs=-1, batch_size=64)(delayed(_vmd_one)(y, int(t)) for t in origins)
            feat_vmd = np.vstack(rows_v)
            rt_vmd = time.time() - t0
            print(f"    [{site}] VMD {feat_vmd.shape} in {rt_vmd:.1f}s", flush=True)

            np.savez(
                CACHE / f"windowed_{site}.npz",
                origins=origins,
                feat_raw=feat_raw,
                feat_emd=feat_emd,
                feat_vmd=feat_vmd,
                rt_emd=rt_emd,
                rt_vmd=rt_vmd,
            )

    # Validation-tuned two-sided windowed VKF via exact O(N) operator
    t0 = time.time()
    best_vkf = (np.inf, None, None)
    for bw_name, bws in VKF_BW_CANDIDATES.items():
        op = FastWindowedVKF(W=W, bws=bws, lags=LAGS)
        Xv = op.transform_origins(y, origins)
        # Score on validation across horizons with Ridge
        sc_list = []
        for h in HORIZONS:
            tgt = origins + h
            tr_m = tgt < val_start
            va_m = (tgt >= val_start) & (tgt < test_start)
            reg = Ridge(alpha=10.0).fit(Xv[tr_m], y[tgt[tr_m]])
            sc_list.append(float(np.sqrt(np.mean((reg.predict(Xv[va_m]) - y[tgt[va_m]]) ** 2))))
        sc = float(np.mean(sc_list))
        if sc < best_vkf[0]:
            best_vkf = (sc, bw_name, Xv)
    rt_vkf = time.time() - t0
    vkf_bw_chosen, feat_vkf = best_vkf[1], best_vkf[2]

    # Causal Harmonic Regression baseline
    t0 = time.time()
    hr = causal_harmonic_regression(y, val_start, horizons=HORIZONS)
    anom = hr["anom"]
    clim = hr["clim"]
    dy1 = np.diff(y, prepend=y[0])
    t_arr = origins.astype(int)
    feat_harm = np.column_stack([
        y[t_arr],
        anom[t_arr],
        anom[t_arr - 1],
        anom[t_arr - 2],
        anom[t_arr - 6],
        anom[t_arr - 13],
        clim[t_arr],
        clim[t_arr] - clim[np.maximum(t_arr - 7, 0)],
        dy1[t_arr],
    ])
    rt_harm = time.time() - t0

    # Proposed Robust Multi-Scale Causal AVKF (validation-selected selectivities)
    t0 = time.time()
    _, rav_run = select_ravkf_on_val(y, val_start, test_start, origins, horizons=HORIZONS)
    feat_cavkf = build_cavkf_state_features(y, rav_run, origins)
    feat_rav20 = np.vstack([
        np.concatenate([rav_run["bands4"][t + 1 - lag, :] for lag in LAGS])
        for t in origins
    ])
    rt_ravkf = time.time() - t0

    runtimes = {
        "Raw": 0.01,
        "HarmReg": rt_harm,
        "EMD": rt_emd,
        "VMD": rt_vmd,
        "VKF_fast_tuned": rt_vkf,
        "C-AVKF_and_select": rt_ravkf,
    }
    features = {
        "Raw": feat_raw,
        "HarmReg": feat_harm,
        "EMD": feat_emd,
        "VMD": feat_vmd,
        "VKF": feat_vkf,
        "RAVKF-20lag": feat_rav20,
        "C-AVKF": feat_cavkf,
    }
    return origins, features, hr, rav_run, vkf_bw_chosen, runtimes


# ===================================================== ogreniciler =======
def fit_predict_tuned(
    learner: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    sample_weight_tr: np.ndarray | None = None,
    base_va: np.ndarray | None = None,
    gpr_n: int = GPR_N,
    svr_grid: tuple = SVR_GRID_WIDE,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    sc = StandardScaler().fit(x_tr)
    x_tr_s, x_va_s, x_te_s = sc.transform(x_tr), sc.transform(x_va), sc.transform(x_te)
    ysc = StandardScaler().fit(y_tr.reshape(-1, 1))
    ytr = ysc.transform(y_tr.reshape(-1, 1)).ravel()
    yva = ysc.transform(y_va.reshape(-1, 1)).ravel()

    info = {}
    if learner == "SVR":
        best = (np.inf, None)
        for par in svr_grid:
            m = SVR(kernel="rbf", **par).fit(x_tr_s, ytr, sample_weight=sample_weight_tr)
            v = float(np.sqrt(np.mean((m.predict(x_va_s) - yva) ** 2)))
            if v < best[0]:
                best = (v, par)
        sw_all = (
            None
            if sample_weight_tr is None
            else np.concatenate([sample_weight_tr, np.ones(yva.size)])
        )
        m = SVR(kernel="rbf", **best[1]).fit(
            np.vstack([x_tr_s, x_va_s]), np.concatenate([ytr, yva]), sample_weight=sw_all
        )
        p_va = ysc.inverse_transform(m.predict(x_va_s).reshape(-1, 1)).ravel()
        p_te = ysc.inverse_transform(m.predict(x_te_s).reshape(-1, 1)).ravel()
        info = {"params": best[1], "val_rmse": best[0]}

    elif learner == "ANN":
        xa = np.vstack([x_tr_s, x_va_s])
        ya = np.concatenate([ytr, yva])
        sw_all = (
            None
            if sample_weight_tr is None
            else np.concatenate([sample_weight_tr, np.ones(yva.size)])
        )
        members = [
            MLPRegressor(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="adam",
                alpha=2e-2,
                max_iter=450,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                batch_size=128,
                learning_rate_init=1e-3,
                random_state=seed + k,
            ).fit(xa, ya, sample_weight=sw_all)
            for k in range(3)
        ]
        p_va = ysc.inverse_transform(
            np.mean([mm.predict(x_va_s) for mm in members], axis=0).reshape(-1, 1)
        ).ravel()
        p_te = ysc.inverse_transform(
            np.mean([mm.predict(x_te_s) for mm in members], axis=0).reshape(-1, 1)
        ).ravel()
        info = {"params": "(32,16) relu adam alpha=0.02 3-seed"}

    elif learner == "GPR":
        m, used_lin = fit_ard_gpr_val_tuned(
            x_tr_s, ytr, x_va_s, yva, ysc=ysc, base_va=base_va, gpr_n=gpr_n, seed=seed
        )
        p_va = ysc.inverse_transform(m.predict(x_va_s).reshape(-1, 1)).ravel()
        p_te = ysc.inverse_transform(m.predict(x_te_s).reshape(-1, 1)).ravel()
        info = {
            "params": f"ARD-GPR lin={used_lin} sf2={m.sf2_:.3f} sn2={m.sn2_:.4f} ell_min={m.ell_.min():.2f}",
            "n_train": gpr_n,
        }
    else:
        raise ValueError(learner)

    lo, hi = float(y_tr.min() - 0.5), float(y_tr.max() + 0.5)
    return np.clip(p_te, lo, hi), np.clip(p_va, lo, hi), info


def select_cavkf_target_mode(
    learner: str,
    X: np.ndarray,
    yt: np.ndarray,
    rav_run: dict,
    origins: np.ndarray,
    h: int,
    tr_m: np.ndarray,
    va_m: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """
    Selects structural target mode in {direct: 0, seasonal: S_{t+h|t}, slow: l_t + S_{t+h|t}}
    strictly on validation split va_m (trained on tr_m only; test split te_m untouched).
    Allows flashy rain rivers to avoid unit-root level overshoot while regulated/snowmelt
    rivers retain multi-month storage persistence.
    """
    candidates = [
        np.zeros(origins.size),
        rav_run["fc_seas"][h][origins],
        rav_run["fc_slow"][h][origins],
    ]
    sc = StandardScaler().fit(X[tr_m])
    x_tr_s, x_va_s = sc.transform(X[tr_m]), sc.transform(X[va_m])

    best_rmse = np.inf
    best_base = candidates[0]
    for base_c in candidates:
        y_rem = yt - base_c
        ysc = StandardScaler().fit(y_rem[tr_m].reshape(-1, 1))
        ytr = ysc.transform(y_rem[tr_m].reshape(-1, 1)).ravel()
        if learner == "ANN":
            m = MLPRegressor(
                hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=2e-2,
                max_iter=300, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                batch_size=128, random_state=seed,
            ).fit(x_tr_s, ytr)
            p_va = ysc.inverse_transform(m.predict(x_va_s).reshape(-1, 1)).ravel()
        elif learner == "SVR":
            p_best = None
            v_best = np.inf
            for par in (
                {"C": 2.0, "gamma": "scale", "epsilon": 0.05},
                {"C": 5.0, "gamma": 0.02, "epsilon": 0.05},
            ):
                m = SVR(kernel="rbf", **par).fit(x_tr_s, ytr)
                pv = ysc.inverse_transform(m.predict(x_va_s).reshape(-1, 1)).ravel()
                rv = float(np.sqrt(np.mean((base_c[va_m] + pv - yt[va_m]) ** 2)))
                if rv < v_best:
                    v_best, p_best = rv, pv
            p_va = p_best
        else:
            # ARD-GPR mode probe must match final-fit capacity. A weak 1100-pt /
            # low-iter probe systematically preferred the direct (zero-base) mode on
            # snowmelt rivers, undoing ARD's use of seasonal/slow structure.
            rng = np.random.default_rng(seed)
            idx_p = rng.choice(x_tr_s.shape[0], size=min(1000, x_tr_s.shape[0]), replace=False)
            idx = rng.choice(x_tr_s.shape[0], size=min(1800, x_tr_s.shape[0]), replace=False)
            q_va_obs = np.exp(yt[va_m])
            best_lin = False
            best_probe = np.inf
            for use_lin in (False, True):
                mp = ExactARDGPR(maxiter=18, maxfun=28, use_linear_mean=use_lin).fit(
                    x_tr_s[idx_p], ytr[idx_p]
                )
                p_log = ysc.inverse_transform(mp.predict(x_va_s).reshape(-1, 1)).ravel()
                rv = float(np.sqrt(np.mean((np.exp(base_c[va_m] + p_log) - q_va_obs) ** 2)))
                if rv < best_probe:
                    best_probe = rv
                    best_lin = use_lin
            m = ExactARDGPR(maxiter=24, maxfun=36, use_linear_mean=best_lin).fit(
                x_tr_s[idx], ytr[idx]
            )
            p_va = ysc.inverse_transform(m.predict(x_va_s).reshape(-1, 1)).ravel()

        rmse_va = float(np.sqrt(np.mean((np.exp(base_c[va_m] + p_va) - np.exp(yt[va_m])) ** 2)))
        if rmse_va < best_rmse:
            best_rmse = rmse_va
            best_base = base_c
    return best_base


def fit_cavkf_peak(
    learner: str,
    x_tr: np.ndarray,
    y_anom_tr: np.ndarray,
    base_tr: np.ndarray,
    y_full_tr: np.ndarray,
    x_va: np.ndarray,
    y_anom_va: np.ndarray,
    base_va: np.ndarray,
    q_va: np.ndarray,
    x_te: np.ndarray,
    base_te: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """
    Peak-aware C-AVKF variant:
    Selects flow-amplitude sample weight gamma_pk in {0.5, 1.5, 3.0} and multiplicative
    smearing/variance correction beta_smear in [1.0, 1.18] on validation Q-space trade-off
    (0.6 * RMSE_overall + 0.4 * RMSE_Q95), keeping overall skill high while cutting Q95 bias.
    """
    q80 = float(np.quantile(y_full_tr, 0.80))
    std_y = float(np.std(y_full_tr))
    z_hi = np.maximum((y_full_tr - q80) / max(std_y, 1e-3), 0.0)
    q95_va = float(np.quantile(q_va, 0.95))
    hi_va = q_va >= q95_va

    best = (np.inf, None, None, None)
    for g_pk in (0.75, 2.0):
        sw = 1.0 + g_pk * np.expm1(np.minimum(z_hi, 1.6))
        p_te_a, p_va_a, _ = fit_predict_tuned(
            learner, x_tr, y_anom_tr, x_va, y_anom_va, x_te, sample_weight_tr=sw
        )
        q_hat_va0 = np.exp(base_va + p_va_a)
        for mult in (1.00, 1.04, 1.08, 1.12):
            qv = q_hat_va0 * mult
            rmse_all = float(np.sqrt(np.mean((qv - q_va) ** 2)))
            rmse_pk = float(np.sqrt(np.mean((qv[hi_va] - q_va[hi_va]) ** 2)))
            obj = 0.65 * rmse_all + 0.35 * rmse_pk
            if obj < best[0]:
                best = (obj, g_pk, mult, np.exp(base_te + p_te_a) * mult)
    return best[3], {"gamma_pk": best[1], "smear_mult": best[2]}


# ========================================================= ana akis ======
def run_all():
    t_start = time.time()
    all_metric_rows = []
    all_dm_rows = []
    all_runtime_rows = []
    all_wilson_rows = []
    sens_rows = []

    for site, sname, regime in STATIONS:
        t_st = time.time()
        dpath = ROOT / "data" / f"usgs_{site}_daily.rdb"
        dates, q, info = A.load_daily(dpath)
        y = np.log(q)
        n = q.size
        val_start, test_start = A.splits(n, dates)
        print(
            f"\n==================== {site} {sname} ({regime}) ====================\n"
            f"  {info['start']}..{info['end']} N={n}  val={dates[val_start]}  test={dates[test_start]}",
            flush=True,
        )

        origins, feats, hr, rav_run, vkf_bw, rt_decomp = get_station_features(
            site, y, dates, val_start, test_start
        )
        print(
            f"  origins={origins.size}  VKF_bw={vkf_bw}  RAVKF_params="
            f"(tau_b={rav_run['params']['tau_base']}, tau_e={rav_run['params']['tau_env']:.0f}, "
            f"c+={rav_run['params']['c_pos']})",
            flush=True,
        )

        for k_rt, v_rt in rt_decomp.items():
            all_runtime_rows.append({
                "site": site,
                "station": sname,
                "stage": f"decomp:{k_rt}",
                "n_origins": int(origins.size),
                "seconds": round(float(v_rt), 3),
                "ms_per_origin": round(1000.0 * float(v_rt) / origins.size, 4),
            })

        preds_station = {}
        obs_station = {}

        for h in HORIZONS:
            tgt = origins + h
            tr_m = tgt < val_start
            va_m = (tgt >= val_start) & (tgt < test_start)
            te_m = tgt >= test_start

            yt = y[tgt]
            obs = q[tgt[te_m]]
            q_va = q[tgt[va_m]]
            q95_te = float(np.quantile(obs, 0.95))
            seas = A.season(dates, tgt)

            preds_h = {}
            preds_h["Persistence"] = q[origins[te_m]]
            preds_h["RAVKF-SS"] = np.exp(rav_run["fc_ss"][h][origins[te_m]])

            # Evaluate all 7 decompositions x 3 learners (strictly NO extra SS input!)
            cavkf_bases = {}
            for d in DECOMPS_MAIN:
                X = np.hstack([feats[d], seas])
                for lrn in LEARNERS:
                    mname = lrn if d == "Raw" else f"{d}-{lrn}"
                    t1 = time.time()
                    if d == "C-AVKF":
                        base_all = select_cavkf_target_mode(
                            lrn, X, yt, rav_run, origins, h, tr_m, va_m
                        )
                        cavkf_bases[lrn] = base_all
                    elif d == "HarmReg":
                        base_all = hr["fc_clim"][h][origins]
                    else:
                        base_all = np.zeros(origins.size)
                    y_target = yt - base_all
                    p_te, _, _ = fit_predict_tuned(
                        lrn, X[tr_m], y_target[tr_m], X[va_m], y_target[va_m], X[te_m],
                        base_va=base_all[va_m],
                    )
                    preds_h[mname] = np.exp(base_all[te_m] + p_te)
                    dt_l = time.time() - t1
                    if site == "01554000" and h == 3:
                        all_runtime_rows.append({
                            "site": site,
                            "station": sname,
                            "stage": f"learner:{mname}_h3",
                            "n_origins": int(tr_m.sum() + va_m.sum()),
                            "seconds": round(dt_l, 2),
                            "ms_per_origin": round(1000.0 * dt_l / max(1, te_m.sum()), 4),
                        })

            # Peak-aware C-AVKF variants (ANN & SVR)
            Xc = np.hstack([feats["C-AVKF"], seas])
            for lrn in ("ANN", "SVR"):
                mname = f"C-AVKF-Peak-{lrn}"
                base_c = cavkf_bases[lrn]
                yan_c = yt - base_c
                pr_pk, pk_info = fit_cavkf_peak(
                    lrn,
                    Xc[tr_m], yan_c[tr_m], base_c[tr_m], yt[tr_m],
                    Xc[va_m], yan_c[va_m], base_c[va_m], q_va,
                    Xc[te_m], base_c[te_m],
                )
                preds_h[mname] = pr_pk

            # Record metrics & summary print
            for mname, pr in preds_h.items():
                met = full_metrics(obs, pr, q95_te)
                row = {
                    "site": site,
                    "station": sname,
                    "regime": regime,
                    "horizon": h,
                    "model": mname,
                    **met,
                }
                all_metric_rows.append(row)
                all_wilson_rows.append({
                    "site": site,
                    "station": sname,
                    "horizon": h,
                    "model": mname,
                    "n_flood_days": met["n_flood_days"],
                    "RMSE_peak": met["RMSE_peak"],
                    "Bias_peak_pct": met["Bias_peak_pct"],
                    "POD": met["POD"],
                    "POD_lo95": met["POD_lo95"],
                    "POD_hi95": met["POD_hi95"],
                    "CSI": met["CSI"],
                    "CSI_lo95": met["CSI_lo95"],
                    "CSI_hi95": met["CSI_hi95"],
                    "FAR": met["FAR"],
                })

            # Concise progress summary for this horizon
            for lrn in LEARNERS:
                r_raw = full_metrics(obs, preds_h[lrn], q95_te)["RMSE"]
                r_cav = full_metrics(obs, preds_h[f"C-AVKF-{lrn}"], q95_te)["RMSE"]
                dm, pv = A.diebold_mariano(preds_h[f"C-AVKF-{lrn}"] - obs, preds_h[lrn] - obs, h)
                print(
                    f"  h={h} {lrn:3s}: Raw={r_raw:7.2f}  C-AVKF={r_cav:7.2f}  "
                    f"DM={dm:+6.2f} (p={pv:.4f})",
                    flush=True,
                )

            # Pairwise DM tests: C-AVKF-{lrn} against Raw, HarmReg, EMD, VMD, VKF, RAVKF-20lag
            for lrn in LEARNERS:
                cand = f"C-AVKF-{lrn}"
                for comp in ("Raw", "HarmReg", "EMD", "VMD", "VKF", "RAVKF-20lag"):
                    ref_name = lrn if comp == "Raw" else f"{comp}-{lrn}"
                    dm_stat, p_raw = A.diebold_mariano(
                        preds_h[cand] - obs, preds_h[ref_name] - obs, h
                    )
                    all_dm_rows.append({
                        "site": site,
                        "station": sname,
                        "regime": regime,
                        "horizon": h,
                        "learner": lrn,
                        "model": cand,
                        "reference": ref_name,
                        "RMSE_model": float(np.sqrt(np.mean((preds_h[cand] - obs) ** 2))),
                        "RMSE_ref": float(np.sqrt(np.mean((preds_h[ref_name] - obs) ** 2))),
                        "DM": dm_stat,
                        "p_raw": p_raw,
                    })

            preds_station[h] = preds_h
            obs_station[h] = (dates[tgt[te_m]], obs)

        # Learner sensitivity analysis on Sunbury at h=3
        if site == "01554000":
            tgt = origins + 3
            tr_m = tgt < val_start
            va_m = (tgt >= val_start) & (tgt < test_start)
            te_m = tgt >= test_start
            yt = y[tgt]
            obs3 = q[tgt[te_m]]
            seas3 = A.season(dates, tgt)
            for d in ("Raw", "EMD", "VMD", "VKF", "C-AVKF"):
                X = np.hstack([feats[d], seas3])
                base_all = rav_run["fc_slow"][3][origins] if d == "C-AVKF" else np.zeros(origins.size)
                ytar = yt - base_all
                # Narrow vs Wide SVR grid
                p_nar, _, _ = fit_predict_tuned(
                    "SVR", X[tr_m], ytar[tr_m], X[va_m], ytar[va_m], X[te_m], svr_grid=A.SVR_GRID
                )
                p_wid, _, _ = fit_predict_tuned(
                    "SVR", X[tr_m], ytar[tr_m], X[va_m], ytar[va_m], X[te_m], svr_grid=SVR_GRID_WIDE
                )
                sens_rows.append({
                    "decomp": d,
                    "experiment": "SVR_narrow_4pt",
                    "RMSE": A.metrics(obs3, np.exp(base_all[te_m] + p_nar))["RMSE"],
                    "NSE": A.metrics(obs3, np.exp(base_all[te_m] + p_nar))["NSE"],
                })
                sens_rows.append({
                    "decomp": d,
                    "experiment": "SVR_wide_7pt_gamma",
                    "RMSE": A.metrics(obs3, np.exp(base_all[te_m] + p_wid))["RMSE"],
                    "NSE": A.metrics(obs3, np.exp(base_all[te_m] + p_wid))["NSE"],
                })
                # GPR N = 1000 vs 2000 vs 3500
                for gn in (1000, 2000, 3500):
                    p_g, _, _ = fit_predict_tuned(
                        "GPR", X[tr_m], ytar[tr_m], X[va_m], ytar[va_m], X[te_m], gpr_n=gn
                    )
                    sens_rows.append({
                        "decomp": d,
                        "experiment": f"GPR_N{gn}",
                        "RMSE": A.metrics(obs3, np.exp(base_all[te_m] + p_g))["RMSE"],
                        "NSE": A.metrics(obs3, np.exp(base_all[te_m] + p_g))["NSE"],
                    })

        # Save station bundle for figures
        np.savez(
            OUT / f"istasyon_{site}.npz",
            dates=dates.astype(str),
            q=q,
            val_start=val_start,
            test_start=test_start,
            origins=origins,
            rav_level=rav_run["level"],
            rav_soil=rav_run["soil"],
            rav_seas=rav_run["seas"],
            rav_quick=rav_run["quick"],
            rav_env_amp=rav_run["env_amp"],
            rav_storm_scale=rav_run["storm_scale"],
            rav_params_json=json.dumps(rav_run["params"]),
            **{f"obs_h{h}": obs_station[h][1] for h in HORIZONS},
            **{f"obsdate_h{h}": obs_station[h][0].astype(str) for h in HORIZONS},
            **{f"pred_h{h}_{k}": v for h in HORIZONS for k, v in preds_station[h].items()},
        )
        print(f"  Station {site} finished in {time.time() - t_st:.1f}s", flush=True)

    # Apply multiplicity corrections BOTH per-station (36 tests) AND globally across all 5 stations!
    p_all = np.array([r["p_raw"] for r in all_dm_rows])
    q_bh_global = bh_fdr(p_all)
    p_holm_global = holm_bonferroni(p_all)
    for idx, r in enumerate(all_dm_rows):
        r["q_BH_global"] = float(q_bh_global[idx])
        r["p_Holm_global"] = float(p_holm_global[idx])

    for site, _, _ in STATIONS:
        idxs = [i for i, r in enumerate(all_dm_rows) if r["site"] == site]
        ps = np.array([all_dm_rows[i]["p_raw"] for i in idxs])
        qs = bh_fdr(ps)
        hs = holm_bonferroni(ps)
        for j, i in enumerate(idxs):
            all_dm_rows[i]["q_BH_station"] = float(qs[j])
            all_dm_rows[i]["p_Holm_station"] = float(hs[j])

    # Write CSV tables
    def _write_csv(path: Path, rows: list[dict]):
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(OUT / "tablo_5istasyon_metrik.csv", all_metric_rows)
    _write_csv(OUT / "tablo_dm_coklu.csv", all_dm_rows)
    _write_csv(OUT / "tablo_calisma_suresi.csv", all_runtime_rows)
    _write_csv(OUT / "tablo_pik_wilson.csv", all_wilson_rows)
    _write_csv(OUT / "tablo_hassasiyet_sunbury.csv", sens_rows)

    # Human-readable master summary
    lines = ["=== 5-CATCHMENT REVISION SUMMARY (NO AVKF-SS EXTRA INPUT) ===", ""]
    for site, sname, regime in STATIONS:
        lines.append(f"Station {site} — {sname} [{regime}]")
        lines.append("  h  Model               RMSE       NSE     KGE   BiasQ95%  POD_Q95[95% Wilson CI]")
        lines.append("  " + "-" * 84)
        sub = [r for r in all_metric_rows if r["site"] == site]
        keep = (
            "Persistence", "RAVKF-SS",
            "ANN", "HarmReg-ANN", "EMD-ANN", "VMD-ANN", "VKF-ANN", "C-AVKF-ANN", "C-AVKF-Peak-ANN",
            "SVR", "HarmReg-SVR", "EMD-SVR", "VMD-SVR", "VKF-SVR", "C-AVKF-SVR", "C-AVKF-Peak-SVR",
            "GPR", "HarmReg-GPR", "EMD-GPR", "VMD-GPR", "VKF-GPR", "C-AVKF-GPR",
        )
        for h in HORIZONS:
            rmap = {r["model"]: r for r in sub if r["horizon"] == h}
            for km in keep:
                if km not in rmap:
                    continue
                r = rmap[km]
                lines.append(
                    f"  {h}  {km:18s} {r['RMSE']:8.2f}  {r['NSE']:7.3f} {r['KGE']:7.3f} "
                    f"{r['Bias_peak_pct']:8.1f}%   {r['POD']:.3f} [{r['POD_lo95']:.3f}, {r['POD_hi95']:.3f}]"
                )
            lines.append("")

    lines.append("=== SIGNIFICANT DM WINS OF C-AVKF (DM < 0, q_BH_station < 0.05) ===")
    for r in all_dm_rows:
        if r["DM"] < 0 and r["q_BH_station"] < 0.05:
            lines.append(
                f"  {r['site']} h={r['horizon']} {r['model']:12s} vs {r['reference']:16s}: "
                f"RMSE {r['RMSE_model']:.2f} vs {r['RMSE_ref']:.2f} | DM={r['DM']:+.2f} "
                f"p={r['p_raw']:.4f} q_BH={r['q_BH_station']:.4f} p_Holm={r['p_Holm_station']:.4f}"
            )

    summary_txt = "\n".join(lines) + "\n"
    (OUT / "tablo_5istasyon_metrik.txt").write_text(summary_txt, encoding="utf-8")
    print(f"\nALL 5 STATIONS COMPLETE in {(time.time() - t_start)/60:.1f} min -> {OUT}", flush=True)


if __name__ == "__main__":
    run_all()
