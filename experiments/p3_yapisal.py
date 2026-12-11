# -*- coding: utf-8 -*-
"""
Durum-uzayi yapisinin iki olasi avantajinin sinanmasi. PROTOKOL VE BASARI OLCUTLERI KOSUDAN ONCE SABITLENDI (bu dosyanin ilk surumu, 2026-11-19).
13 istasyon-donem (ana 5, kaydir 5, yeni 3), ufuk h = 1, 3, 7, ogrenici ANN (ana protokolle ayni kod ve tohum). Hicbir ayar test verisiyle yapilmaz.

DENEY 1: %90 tahmin araligi (ln Q uzayi, test donemi)
  K   AVKF-SS, Kalman tahmin dagilimi (Gauss): ortalama +/- 1.645 * sqrt(h-adim tahmin varyansi). Kalibrasyon verisi kullanmaz.
  KE  AVKF-SS ortalamasi + dogrulama donemi artiklarinin %5 ve %95 kantilleri
  P   Persistence + dogrulama donemi h-adim farklarinin kantilleri
  R   Ham gecikme ANN + dogrulama donemi artik kantilleri (artiklar yalniz egitim verisiyle egitilmis modelden; ornek disi)
  A   AVKF (secilen surum) ANN + ayni yontem
  Olcutler: kapsama (hedef 0.90), ortalama genislik (ln), aralik skoru (Winkler, alfa 0.10; kucuk iyi), Q95 ustu gozlemlerde kapsama.
  BASARI OLCUTU (K icin): hucrelerin en az 2/3'unde kapsama [0.87, 0.93] VE K'nin aralik skoru / R'nin aralik skoru medyani <= 1.05.

DENEY 2: tahmin aninda eksik veri. Orijin t'den onceki son g gunun (t-g+1 .. t) olcumu yok, g = 1, 3, 7. Hedef y(t+h). Modeller eksiksiz veriyle egitilmis.
  raw_locf   Ham gecikme ANN (ufuk h modeli); eksik gecikmeler son olcumle (t-g) doldurulur
  avkf_prop  AVKF ANN (ufuk h modeli); filtre t-g'den itibaren guncellemesiz ilerletilir, eksik gunlerin bilesenleri ve SS girdisi bu ilerletilmis durumdan
  ss_gap     AVKF-SS, t-g'den (h+g) adim
  pers_gap   y(t-g)
  raw_ded    Ham gecikme ANN, toplam ufuk (h+g) icin ayrica egitilmis, orijin t-g (yeniden egitim gerektiren adil referans)
  Olcut: test RMSE (debi uzayi). HLN-DM ufku h+g.
  BASARI OLCUTU (avkf_prop icin): hucrelerin en az 2/3'unde raw_locf'tan dusuk RMSE VE medyan fark <= -%2 VE raw_ded'e gore medyan fark <= +%2.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P  # noqa: E402
import p3_analiz_set as S  # noqa: E402
from avkf import VKFState  # noqa: E402

A, C = P.A, P.C
HZ, GAPS, LAGS = (1, 3, 7), (1, 3, 7), tuple(A.LAGS)
ALPHA, ZQ = 0.10, 1.6448536269514722
OUT = P.OUT / "yapisal"
F1, F2 = A.AVKF_FREQS


def hrow(t):
    h = np.zeros(7)
    h[0] = 1.0
    h[2], h[3] = np.cos(2 * np.pi * F1 * t), -np.sin(2 * np.pi * F1 * t)
    h[4], h[5] = np.cos(2 * np.pi * F2 * t), -np.sin(2 * np.pi * F2 * t)
    h[6] = 1.0
    return h


def kalman(p, y, var_from):
    """VKFState.filter ile ayni ozyineleme; ek olarak h = 1, 3, 7 icin tahmin varyansi (t >= var_from)."""
    n, N = 7, y.size
    F = np.eye(n); F[0, 1] = 1.0; F[1, 1] = p["phi"]; F[6, 6] = p["rho"]
    Q = np.zeros((n, n)); Q[1, 1] = p["q_slope"]; Q[2, 2] = Q[3, 3] = p["q_env"][0]; Q[4, 4] = Q[5, 5] = p["q_env"][1]; Q[6, 6] = p["q_u"]
    R = p["R"]
    x = np.zeros(n); x[0] = y[0]
    Pm = np.diag([1.0, 1e-2, 1e-1, 1e-1, 1e-1, 1e-1, 1e-1])
    X = np.zeros((N, n))
    var = {h: np.full(N, np.nan) for h in HZ}
    for t in range(N):
        if t > 0:
            x = F @ x
            Pm = F @ Pm @ F.T + Q
        h = hrow(t)
        Sv = float(h @ Pm @ h) + R
        nu = y[t] - float(h @ x)
        Kg = (Pm @ h) / Sv
        x = x + Kg * nu
        Pm = Pm - np.outer(Kg, h @ Pm)
        Pm = 0.5 * (Pm + Pm.T)
        X[t] = x
        if t >= var_from:
            Pp = Pm
            for j in range(1, 8):
                Pp = F @ Pp @ F.T + Q
                if j in HZ:
                    hh = hrow(t + j)
                    var[j][t] = float(hh @ Pp @ hh) + R
    return X, var, F


def propagate(X, F, jmax):
    """prop[j][b] = b gunundeki durumdan guncellemesiz j adim ilerletilmis bilesenler (b+j gunu icin). prop[0] = filtrelenmis bilesenler."""
    N = X.shape[0]
    days = np.arange(N, dtype=float)
    out, Fj = {}, np.eye(7)
    for j in range(jmax + 1):
        Xj = X @ Fj.T
        d = days + j
        out[j] = np.column_stack([Xj[:, 0],
                                  Xj[:, 2] * np.cos(2 * np.pi * F1 * d) - Xj[:, 3] * np.sin(2 * np.pi * F1 * d),
                                  Xj[:, 4] * np.cos(2 * np.pi * F2 * d) - Xj[:, 5] * np.sin(2 * np.pi * F2 * d),
                                  Xj[:, 6]])
        Fj = F @ Fj
    return out


def avkf_feat(prop, keep, t, g):
    cols = []
    for lag in LAGS:
        if lag - 1 >= g:
            cols.append(prop[0][t - lag + 1][:, keep])
        else:
            cols.append(prop[g - lag + 1][t - g][:, keep])
    return np.hstack(cols)


def raw_feat(y, t, g):
    return np.column_stack([y[t - lag + 1] if lag - 1 >= g else y[t - g] for lag in LAGS])


def ann(x_tr, y_tr, x_va, y_va, x_te):
    return C.fit_predict_tuned("ANN", x_tr, y_tr, x_va, y_va, x_te)[0]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def interval_metrics(lo, hi, yobs, hi_mask):
    cov = float(np.mean((yobs >= lo) & (yobs <= hi)))
    width = float(np.mean(hi - lo))
    isc = float(np.mean((hi - lo) + (2 / ALPHA) * np.maximum(lo - yobs, 0) + (2 / ALPHA) * np.maximum(yobs - hi, 0)))
    covh = float(np.mean((yobs[hi_mask] >= lo[hi_mask]) & (yobs[hi_mask] <= hi[hi_mask])))
    return dict(coverage=cov, width=width, interval_score=isc, coverage_Q95=covh)


def run_site(tag, sid):
    t0 = time.time()
    Sd = S.SETS[tag]
    pre = P.OUT if tag == "ana" else P.OUT / tag
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    y = np.log(q)
    N = y.size
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    p = json.loads(((P.PARAMS / f"avkf_{sid}.json") if tag == "ana" else (pre / f"avkf_params_{sid}.json")).read_text())
    X, var, F = kalman(p, y, vs - 8)
    prop = propagate(X, F, 14)
    zk = np.load(pre / f"preds_clean_{sid}.npz", allow_pickle=True)
    keep = [int(k) for k in zk["keep"]]
    # denetim: ozyineleme VKFState ile ayni
    ref = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"]).filter(y, horizons=HZ)
    chk_c = float(np.max(np.abs(ref["comps"] - prop[0])))
    chk_f = max(float(np.max(np.abs(ref["forecasts"][h][: N - h] - prop[h].sum(1)[: N - h]))) for h in HZ)
    pm = {j: prop[j].sum(1) for j in range(15)}
    gap_rows, int_rows, chk_m = [], [], 0.0
    for h in HZ:
        tgt = origins + h
        tr, va, te = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        t_te, T = origins[te], tgt[te]
        obs = q[T]
        assert np.allclose(obs, z[f"obs_h{h}"])
        yt = y[tgt]
        seas = A.season(dates, tgt)
        seasT = A.season(dates, T)
        # ---- ana modeller (eksiksiz egitim); test girdileri: eksiksiz + uc bosluk uzunlugu
        Xr = np.hstack([raw_feat(y, origins, 0), seas])
        Xr_te = np.vstack([np.hstack([raw_feat(y, t_te, g), seasT]) for g in (0,) + GAPS])
        pr = np.exp(ann(Xr[tr], yt[tr], Xr[va], yt[va], Xr_te)).reshape(4, -1)
        Xa = np.hstack([avkf_feat(prop, keep, origins, 0), seas, pm[h][origins][:, None]])
        Xa_te = np.vstack([np.hstack([avkf_feat(prop, keep, t_te, g), seasT, pm[h + g][t_te - g][:, None]]) for g in (0,) + GAPS])
        pa = np.exp(ann(Xa[tr], yt[tr], Xa[va], yt[va], Xa_te)).reshape(4, -1)
        chk_m = max(chk_m, float(np.max(np.abs(pr[0] - z[f"pred_h{h}_ANN"]) / z[f"pred_h{h}_ANN"])),
                    float(np.max(np.abs(pa[0] - zk[f"pred_h{h}_AVKF+SS-c-ANN"]) / zk[f"pred_h{h}_AVKF+SS-c-ANN"])))
        # ---- DENEY 2
        for gi, g in enumerate(GAPS, start=1):
            L = h + g
            ok = origins + L < N
            tgtL = origins[ok] + L
            trL, vaL = tgtL < vs, (tgtL >= vs) & (tgtL < ts)
            Xd = np.hstack([raw_feat(y, origins[ok], 0), A.season(dates, tgtL)])
            Xd_te = np.hstack([raw_feat(y, T - L, 0), seasT])
            pded = np.exp(ann(Xd[trL], y[tgtL][trL], Xd[vaL], y[tgtL][vaL], Xd_te))
            pss = np.exp(pm[L][t_te - g])
            ppe = q[t_te - g]
            dm1, p1 = A.diebold_mariano(pa[gi] - obs, pr[gi] - obs, L)
            dm2, p2 = A.diebold_mariano(pa[gi] - obs, pded - obs, L)
            gap_rows.append(dict(set=tag, site=sid, station=S.NAMES[sid], horizon=h, gap=g, RMSE_raw_complete=rmse(pr[0], obs), RMSE_avkf_complete=rmse(pa[0], obs),
                                 RMSE_raw_locf=rmse(pr[gi], obs), RMSE_avkf_prop=rmse(pa[gi], obs), RMSE_ss_gap=rmse(pss, obs), RMSE_pers_gap=rmse(ppe, obs),
                                 RMSE_raw_ded=rmse(pded, obs), DM_avkf_vs_locf=dm1, p_avkf_vs_locf=p1, DM_avkf_vs_ded=dm2, p_avkf_vs_ded=p2))
        # ---- DENEY 1
        yobs = y[T]
        himask = obs >= np.quantile(obs, 0.95)
        tv = np.arange(vs - h, ts - h)          # dogrulama hedefleri vs .. ts-1, gunluk
        yv = y[tv + h]
        seasV = A.season(dates, tv + h)
        k = int(0.85 * int(tr.sum()))
        pv_r = ann(Xr[tr][:k], yt[tr][:k], Xr[tr][k:], yt[tr][k:], np.hstack([raw_feat(y, tv, 0), seasV]))
        pv_a = ann(Xa[tr][:k], yt[tr][:k], Xa[tr][k:], yt[tr][k:], np.hstack([avkf_feat(prop, keep, tv, 0), seasV, pm[h][tv][:, None]]))
        mu_k = pm[h][t_te]
        sd_k = np.sqrt(var[h][t_te])
        cands = {"K": (mu_k - ZQ * sd_k, mu_k + ZQ * sd_k)}
        for nm, mu_te, res in (("KE", mu_k, yv - pm[h][tv]), ("P", y[t_te], yv - y[tv]), ("R", np.log(pr[0]), yv - pv_r), ("A", np.log(pa[0]), yv - pv_a)):
            ql, qh = np.quantile(res, [ALPHA / 2, 1 - ALPHA / 2])
            cands[nm] = (mu_te + ql, mu_te + qh)
        for nm, (lo, hi) in cands.items():
            int_rows.append(dict(set=tag, site=sid, station=S.NAMES[sid], horizon=h, method=nm, **interval_metrics(lo, hi, yobs, himask)))
    print(f"[{tag}:{sid}] bitti {(time.time() - t0) / 60:.1f} dk | denetim: bilesen {chk_c:.1e}, SS tahmini {chk_f:.1e}, kayitli ANN tahminleri {chk_m:.1e}", flush=True)
    return gap_rows, int_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(tag, sid) for tag, Sd in S.SETS.items() for sid in Sd["sites"]]
    res = Parallel(n_jobs=2)(delayed(run_site)(*j) for j in jobs)
    gaps = [r for g, _ in res for r in g]
    ints = [r for _, i in res for r in i]
    for name, rows in (("tablo_eksik_veri.csv", gaps), ("tablo_tahmin_araligi.csv", ints)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("YAPISAL_BITTI", flush=True)


if __name__ == "__main__":
    main()
