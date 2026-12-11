# -*- coding: utf-8 -*-
"""
Ek kontroller 2 (revize makale):
  D) Geri donusum yanliligi: Duan duzeltme carpani s = ortalama(exp(e_dogrulama)); e yalniz egitimle uyumlanmis ANN'in dogrulama
     artigi (ln Q). Test tahmini: s * kayitli standart tahmin. Ana kume, ANN, Raw ve AVKF.
  E) Daha uzun ufuk: h = 14 gun, ANN; Raw, AVKF (secilen), EMD, VMD (onbellekteki pencereli ozellikler) ve persistence; 13 istasyon-donem.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P
import p3_analiz_set as S
import p3_ek_kontroller as E
from avkf import VKFState
A, C = P.A, P.C
SP = P.SP
OUT = P.OUT / "ek_kontrol"
H2 = 14


def cache_path(tag, sid):
    if tag == "ana":
        return (SP / "stage1/ana/ozellikler.npz") if sid == "01554000" else (SP / f"stage1/ana/cache/windowed_{sid}.npz")
    if tag == "kaydir":
        return SP / f"stage1/kaydir/cache/windowed_{sid}.npz"
    return SP / f"stage1/yeni/yeni_{sid}/cache/windowed_{sid}.npz"


def job_duan(sid):
    F = E.features("ana", sid); rows = []
    for h in P.HZ:
        d = F[h]; thr = float(np.quantile(d["obs"], 0.95))
        for v in ("Raw", "AVKF"):
            X, yt, tr, va = d[v], d["yt"], d["tr"], d["va"]
            pv = E.ann_train_only(X[tr], yt[tr], X[va], None)
            s = float(np.mean(np.exp(yt[va] - pv)))
            for nm, pr in (("standard", d["std"][v]), ("smearing", d["std"][v] * s)):
                m = C.full_metrics(d["obs"], pr, thr)
                rows.append(dict(site=sid, station=S.NAMES[sid], horizon=h, input=v, variant=nm, factor=(s if nm == "smearing" else 1.0), RMSE=m["RMSE"],
                                 RMSE_peak=m["RMSE_peak"], Bias_peak_pct=m["Bias_peak_pct"], bias_pct=100 * float(np.mean(pr - d["obs"]) / np.mean(d["obs"]))))
    print(f"[duan {sid}] bitti", flush=True)
    return rows


def job_h14(tag, sid, check=False):
    Sd = S.SETS[tag]
    pre = P.OUT if tag == "ana" else P.OUT / tag
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]"); q = np.asarray(z["q"], float); y = np.log(q); n = y.size
    vs, ts = int(z["val_start"]), int(z["test_start"]); origins = np.asarray(z["origins"]).astype(int)
    p = json.loads(((P.PARAMS / f"avkf_{sid}.json") if tag == "ana" else (pre / f"avkf_params_{sid}.json")).read_text())
    run = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"]).filter(y, horizons=(7, H2))
    keep = [int(k) for k in np.load(pre / f"preds_clean_{sid}.npz", allow_pickle=True)["keep"]]
    fa = np.vstack([np.concatenate([run["comps"][t - lag + 1, keep] for lag in A.LAGS]) for t in origins])
    fr = np.vstack([[y[t - lag + 1] for lag in A.LAGS] for t in origins])
    zc = np.load(cache_path(tag, sid), allow_pickle=True)
    same = np.array_equal(np.asarray(zc["origins"]).astype(int), origins)
    fe = zc["feat_EMD"] if "feat_EMD" in zc.files else zc["feat_emd"]
    fv = zc["feat_VMD"] if "feat_VMD" in zc.files else zc["feat_vmd"]
    rows = []
    for h in ((7,) if check else (H2,)):
        ok = origins + h < n
        o = origins[ok]; tgt = o + h
        tr, va, te = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        seas = A.season(dates, tgt); obs = q[tgt[te]]
        Xs = {"Raw": np.hstack([fr[ok], seas]), "AVKF": np.hstack([fa[ok], seas, run["forecasts"][h][o][:, None]])}
        if same:
            Xs["EMD"] = np.hstack([fe[ok], seas]); Xs["VMD"] = np.hstack([fv[ok], seas])
        pr = {"Persistence": q[o[te]]}
        for v, X in Xs.items():
            if check and v not in ("EMD",):
                continue
            p_te, _, _ = C.fit_predict_tuned("ANN", X[tr], y[tgt][tr], X[va], y[tgt][va], X[te])
            pr[v] = np.exp(p_te)
        rm = lambda a: float(np.sqrt(np.mean((a - obs) ** 2)))  # noqa: E731
        if check and h == 7:
            st = z["pred_h7_EMD-ANN"]
            print(f"[kontrol {tag}:{sid}] EMD-ANN h=7 yeniden {rm(pr['EMD']):.3f}  kayitli {float(np.sqrt(np.mean((st - q[(origins + 7)[(origins + 7) >= ts]]) ** 2))):.3f}", flush=True)
            continue
        r = dict(set=tag, site=sid, station=S.NAMES[sid], horizon=h, n_test=int(te.sum()), cache_origins_match=bool(same), RMSE_Persistence=rm(pr["Persistence"]))
        for v in ("Raw", "AVKF", "EMD", "VMD"):
            r[f"RMSE_{v}"] = rm(pr[v]) if v in pr else ""
            if v != "Raw" and v in pr and v != "Persistence":
                pass
        for v in ("Raw", "EMD", "VMD"):
            if v in pr:
                dm, pv = A.diebold_mariano(pr["AVKF"] - obs, pr[v] - obs, h)
                r[f"DM_AVKF_vs_{v}"] = dm; r[f"p_AVKF_vs_{v}"] = pv
        r["NSE_Raw"] = 1 - float(np.sum((pr["Raw"] - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))
        r["NSE_AVKF"] = 1 - float(np.sum((pr["AVKF"] - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))
        rows.append(r)
    print(f"[h14 {tag}:{sid}] bitti (onbellek uyumlu: {same})", flush=True)
    return rows


def wcsv(name, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [delayed(job_h14)(t, s) for t, Sd in S.SETS.items() for s in Sd["sites"]] + [delayed(job_duan)(s) for s in S.MAIN5]
    res = Parallel(n_jobs=2)(jobs)
    wcsv("tablo_h14.csv", [r for rr in res[:13] for r in rr])
    wcsv("tablo_duan.csv", [r for rr in res[13:] for r in rr])
    print("EK2_BITTI", flush=True)
