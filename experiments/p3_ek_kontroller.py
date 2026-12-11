# -*- coding: utf-8 -*-
"""
Revize makale icin ek kontroller (secilen AVKF surumu ve ham gecikme; ayni protokol ve test gunleri):
  A) Tepe agirlikli egitim: ANN, ana kume 5 istasyon x 3 ufuk. v2'deki tarif (p2_common.fit_peak, oos=True):
     agirlik w = 1 + g*expm1(min(z,1.6)), z = (y - Q80)/std; g in (0.75, 2.0); carpan in (1.00, 1.04, 1.08, 1.12); secim dogrulamada
     0.65*RMSE + 0.35*RMSE_Q95, dogrulama tahminleri yalniz egitimle uyumlanmis modelden; son uyum egitim+dogrulama.
  B) Gradyan artirma ogrenicisi: HistGradientBoosting (v2 paket ayari), 13 istasyon-donem x 3 ufuk.
  C) Ogrenici duyarliligi: Sunbury; GPR alt-orneklem N = 1000, 2000, 3500 (h = 3) ve dar SVR izgarasi (h = 1, 3, 7).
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P  # noqa: E402
import p3_analiz_set as S  # noqa: E402
from avkf import VKFState  # noqa: E402

A, C = P.A, P.C
OUT = P.OUT / "ek_kontrol"
PK_G, PK_MULT = (0.75, 2.0), (1.00, 1.04, 1.08, 1.12)


def peak_weights(y_tr, g):
    q80 = float(np.quantile(y_tr, 0.80)); sd = float(np.std(y_tr))
    return 1.0 + g * np.expm1(np.minimum(np.maximum((y_tr - q80) / max(sd, 1e-3), 0.0), 1.6))


def ann_train_only(x_tr, y_tr, x_va, sw, seed=42):
    sc = StandardScaler().fit(x_tr); xs, xv = sc.transform(x_tr), sc.transform(x_va)
    ysc = StandardScaler().fit(y_tr.reshape(-1, 1)); yz = ysc.transform(y_tr.reshape(-1, 1)).ravel()
    mem = [MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=2e-2, max_iter=450, early_stopping=True,
                        validation_fraction=0.15, n_iter_no_change=20, batch_size=128, learning_rate_init=1e-3, random_state=seed + k).fit(xs, yz, sample_weight=sw)
           for k in range(3)]
    p = ysc.inverse_transform(np.mean([m.predict(xv) for m in mem], axis=0).reshape(-1, 1)).ravel()
    return np.clip(p, float(y_tr.min() - 0.5), float(y_tr.max() + 0.5))


def gbm(x_tr, y_tr, x_va, y_va, x_te, seed=42):
    sc = StandardScaler().fit(x_tr)
    m = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                      early_stopping=False, random_state=seed).fit(sc.transform(np.vstack([x_tr, x_va])), np.concatenate([y_tr, y_va]))
    return np.clip(m.predict(sc.transform(x_te)), float(y_tr.min() - 0.5), float(y_tr.max() + 0.5))


def features(tag, sid):
    Sd = S.SETS[tag]
    pre = P.OUT if tag == "ana" else P.OUT / tag
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]"); q = np.asarray(z["q"], float); y = np.log(q)
    vs, ts = int(z["val_start"]), int(z["test_start"]); origins = np.asarray(z["origins"]).astype(int)
    p = json.loads(((P.PARAMS / f"avkf_{sid}.json") if tag == "ana" else (pre / f"avkf_params_{sid}.json")).read_text())
    run = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"]).filter(y, horizons=A.HORIZONS)
    zk = np.load(pre / f"preds_clean_{sid}.npz", allow_pickle=True)
    keep = [int(k) for k in zk["keep"]]
    fa = np.vstack([np.concatenate([run["comps"][t - lag + 1, keep] for lag in A.LAGS]) for t in origins])
    fr = np.vstack([[y[t - lag + 1] for lag in A.LAGS] for t in origins])
    out = {}
    for h in P.HZ:
        tgt = origins + h
        tr, va, te = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        seas = A.season(dates, tgt)
        out[h] = dict(tr=tr, va=va, te=te, yt=y[tgt], obs=q[tgt[te]], q_va=q[tgt[va]], Raw=np.hstack([fr, seas]),
                      AVKF=np.hstack([fa, seas, run["forecasts"][h][origins][:, None]]),
                      std={"Raw": z[f"pred_h{h}_ANN"], "AVKF": zk[f"pred_h{h}_AVKF+SS-c-ANN"]},
                      std_all={(v, l): (z[f"pred_h{h}_{l}"] if v == "Raw" else zk[f"pred_h{h}_AVKF+SS-c-{l}"]) for v in ("Raw", "AVKF") for l in ("ANN", "SVR", "GPR")})
    return out


def job_peak(sid):
    F = features("ana", sid); rows = []
    for h in P.HZ:
        d = F[h]; thr = float(np.quantile(d["obs"], 0.95)); hi_va = d["q_va"] >= float(np.quantile(d["q_va"], 0.95))
        for v in ("Raw", "AVKF"):
            X, yt, tr, va, te = d[v], d["yt"], d["tr"], d["va"], d["te"]
            best = (np.inf, None, None)
            for g in PK_G:
                q0 = np.exp(ann_train_only(X[tr], yt[tr], X[va], peak_weights(yt[tr], g)))
                for mult in PK_MULT:
                    qv = q0 * mult
                    obj = 0.65 * float(np.sqrt(np.mean((qv - d["q_va"]) ** 2))) + 0.35 * float(np.sqrt(np.mean((qv[hi_va] - d["q_va"][hi_va]) ** 2)))
                    if obj < best[0]:
                        best = (obj, g, mult)
            _, g, mult = best
            p_te, _, _ = C.fit_predict_tuned("ANN", X[tr], yt[tr], X[va], yt[va], X[te], sample_weight_tr=peak_weights(yt[tr], g))
            pk = np.exp(p_te) * mult
            for nm, pr in (("standard", d["std"][v]), ("peak", pk)):
                m = C.full_metrics(d["obs"], pr, thr)
                rows.append(dict(site=sid, station=S.NAMES[sid], horizon=h, input=v, training=nm, g=(g if nm == "peak" else ""), mult=(mult if nm == "peak" else ""),
                                 RMSE=m["RMSE"], RMSE_peak=m["RMSE_peak"], Bias_peak_pct=m["Bias_peak_pct"], POD=m["POD"], CSI=m["CSI"], FAR=m["FAR"]))
    print(f"[tepe {sid}] bitti", flush=True)
    return rows


def job_gbm(tag, sid):
    F = features(tag, sid); rows = []
    for h in P.HZ:
        d = F[h]; pr = {}
        for v in ("Raw", "AVKF"):
            X, yt, tr, va, te = d[v], d["yt"], d["tr"], d["va"], d["te"]
            pr[v] = np.exp(gbm(X[tr], yt[tr], X[va], yt[va], X[te]))
        dm, p = A.diebold_mariano(pr["AVKF"] - d["obs"], pr["Raw"] - d["obs"], h)
        rm = lambda a: float(np.sqrt(np.mean((a - d["obs"]) ** 2)))  # noqa: E731
        rows.append(dict(set=tag, site=sid, station=S.NAMES[sid], horizon=h, RMSE_Raw_GBM=rm(pr["Raw"]), RMSE_AVKF_GBM=rm(pr["AVKF"]), DM=dm, p=p,
                         RMSE_Raw_best3=min(rm(d["std_all"][("Raw", l)]) for l in ("ANN", "SVR", "GPR")), RMSE_Raw_ANN=rm(d["std_all"][("Raw", "ANN")])))
    print(f"[gbm {tag}:{sid}] bitti", flush=True)
    return rows


def job_sens(kind, h, v, par):
    F = features("ana", "01554000")[h]
    X, yt, tr, va, te = F[v], F["yt"], F["tr"], F["va"], F["te"]
    t0 = time.time()
    if kind == "GPR_N":
        p_te, _, _ = C.fit_predict_tuned("GPR", X[tr], yt[tr], X[va], yt[va], X[te], gpr_n=par)
    else:
        p_te, _, _ = C.fit_predict_tuned("SVR", X[tr], yt[tr], X[va], yt[va], X[te], svr_grid=(A.SVR_GRID if par == "narrow" else C.SVR_GRID_WIDE))
    r = float(np.sqrt(np.mean((np.exp(p_te) - F["obs"]) ** 2)))
    print(f"[duyarlilik {kind} h={h} {v} {par}] RMSE {r:.2f} ({time.time() - t0:.0f} s)", flush=True)
    return dict(experiment=kind, horizon=h, input=v, setting=par, RMSE=r, seconds=round(time.time() - t0, 1))


def wcsv(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [delayed(job_peak)(s) for s in S.MAIN5] + [delayed(job_gbm)(t, s) for t, Sd in S.SETS.items() for s in Sd["sites"]]
    jobs += [delayed(job_sens)("SVR_grid", h, v, g) for h in P.HZ for v in ("Raw", "AVKF") for g in ("narrow", "wide")]
    jobs += [delayed(job_sens)("GPR_N", 3, v, n) for v in ("Raw", "AVKF") for n in (1000, 2000, 3500)]
    res = Parallel(n_jobs=2)(jobs)
    wcsv("tablo_tepe_agirlikli.csv", [r for rr in res[:5] for r in rr])
    wcsv("tablo_gbm.csv", [r for rr in res[5:18] for r in rr])
    wcsv("tablo_ogrenici_duyarlilik.csv", res[18:])
    print("EK_BITTI", flush=True)
