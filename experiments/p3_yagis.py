# -*- coding: utf-8 -*-
"""
Yagis girdili deney (protokol OKU_BENI_P7.txt icinde, veri gelmeden once sabitlendi).
Modeller: Raw, Raw+P, AVKF, AVKF+P (birincil) ve Raw+PT, AVKF+PT (ikincil: yagis + sicaklik). Ogreniciler ANN, SVR, GPR; h = 1, 3, 7.
AVKF = secilen surum (sabit bilesenler cikarilmis, SS girdili); filtre ve parametreleri degismez (yalniz debi).
Daymet 1980'de basladigi icin tum modeller yagis ozelliklerinin tanimli oldugu orijinlerle (1980-01-30 sonrasi) egitilir; test Daymet'in son gununde biter.
Yagis ozellikleri (orijin t'de bilinen): log1p(P_t), log1p(P_{t-1}), log1p(P_{t-2}), log1p(toplam P_{t-6..t-3}), log1p(toplam P_{t-29..t-7}).
Sicaklik ozellikleri: tmax_t, tmin_t, son 7 gunun ortalama sicakligi.

  python p3_yagis.py --yagis <klasor> [--learners ANN,SVR,GPR] [--only ana:02177000]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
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

A = P.A
OUT = P.OUT / "yagis"
VARIANTS = ("Raw", "Raw+P", "AVKF", "AVKF+P", "Raw+PT", "AVKF+PT")


def load_met(folder, sid, dates):
    f = Path(folder) / f"yagis_{sid}.csv"
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    d = np.array([r["date"] for r in rows], dtype="datetime64[D]")
    idx = (dates - d[0]).astype(int)
    ok = (idx >= 0) & (idx < d.size)
    assert np.all(np.diff(d).astype(int) == 1), "yagis dosyasinda tarih boslugu var"
    out = {}
    for k in ("prcp_mm", "tmax_c", "tmin_c"):
        v = np.array([float(r[k]) for r in rows])
        a = np.full(dates.size, np.nan)
        a[ok] = v[idx[ok]]
        out[k] = a
    return out, str(d[0]), str(d[-1])


def met_features(met):
    p = met["prcp_mm"]
    n = p.size
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(p, nan=0.0))])
    bad = np.concatenate([[0], np.cumsum(np.isnan(p).astype(int))])

    def wsum(a, b):  # toplam p[t-a .. t-b], a >= b
        t = np.arange(n)
        lo, hi = t - a, t - b + 1
        v = np.full(n, np.nan)
        m = lo >= 0
        v[m] = cs[hi[m]] - cs[lo[m]]
        v[m & ((bad[np.clip(hi, 0, n)] - bad[np.clip(lo, 0, n)]) > 0)] = np.nan
        return v
    lag = lambda k: np.concatenate([np.full(k, np.nan), p[: n - k]]) if k else p  # noqa: E731
    Pf = np.column_stack([np.log1p(lag(0)), np.log1p(lag(1)), np.log1p(lag(2)), np.log1p(wsum(6, 3)), np.log1p(wsum(29, 7))])
    tm = 0.5 * (met["tmax_c"] + met["tmin_c"])
    c2 = np.concatenate([[0.0], np.cumsum(np.nan_to_num(tm, nan=0.0))])
    t = np.arange(n)
    m7 = np.full(n, np.nan)
    ok = t >= 6
    m7[ok] = (c2[t[ok] + 1] - c2[t[ok] - 6]) / 7.0
    m7[np.isnan(wsum(6, 0))] = np.nan
    Tf = np.column_stack([met["tmax_c"], met["tmin_c"], m7])
    return Pf, Tf


def run_site(tag, sid, folder, learners, n_jobs=2):
    OUT.mkdir(parents=True, exist_ok=True)
    pf = OUT / f"preds_{tag}_{sid}.npz"
    if pf.exists():
        print(f"[{tag}:{sid}] hazir", flush=True)
        return
    t0 = time.time()
    Sd = S.SETS[tag]
    pre = P.OUT if tag == "ana" else P.OUT / tag
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    y = np.log(q)
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins_all = np.asarray(z["origins"]).astype(int)
    met, m0, m1 = load_met(folder, sid, dates)
    Pf, Tf = met_features(met)
    valid = ~np.isnan(Pf[origins_all]).any(axis=1) & ~np.isnan(Tf[origins_all]).any(axis=1)
    origins = origins_all[valid]
    p = json.loads(((P.PARAMS / f"avkf_{sid}.json") if tag == "ana" else (pre / f"avkf_params_{sid}.json")).read_text())
    run = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"]).filter(y, horizons=A.HORIZONS)
    keep = [int(k) for k in np.load(pre / f"preds_clean_{sid}.npz", allow_pickle=True)["keep"]]
    comps = run["comps"]
    feat_a = np.vstack([np.concatenate([comps[t - lag + 1, keep] for lag in A.LAGS]) for t in origins])
    feat_r = np.vstack([[y[t - lag + 1] for lag in A.LAGS] for t in origins])
    jobs, store, info = [], {}, {}
    for h in P.HZ:
        tgt = origins + h
        tr, va, te = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        seas = A.season(dates, tgt)
        ss = run["forecasts"][h][origins][:, None]
        Xs = {"Raw": np.hstack([feat_r, seas]), "AVKF": np.hstack([feat_a, seas, ss])}
        Xs["Raw+P"] = np.hstack([Xs["Raw"], Pf[origins]]); Xs["AVKF+P"] = np.hstack([Xs["AVKF"], Pf[origins]])
        Xs["Raw+PT"] = np.hstack([Xs["Raw+P"], Tf[origins]]); Xs["AVKF+PT"] = np.hstack([Xs["AVKF+P"], Tf[origins]])
        store[f"obs_h{h}"] = q[tgt[te]]
        store[f"tgt_h{h}"] = tgt[te]
        info[h] = (int(tr.sum()), int(va.sum()), int(te.sum()))
        for v in VARIANTS:
            for l in learners:
                jobs.append((h, v, l, Xs[v], y[tgt], tr, va, te, None, origins))
    res = Parallel(n_jobs=n_jobs)(delayed(P.task)(*j) for j in jobs)
    for h, v, l, pred, mode, dt in res:
        store[f"pred_h{h}_{v}-{l}"] = pred
    # ana protokoldeki (tam egitim penceresi) Raw-ANN ile ayni test gunlerinde karsilastirma, bilgi icin
    np.savez_compressed(pf, **store, meta=json.dumps(dict(tag=tag, site=sid, met_first=m0, met_last=m1, n_train_val_test={str(k): v for k, v in info.items()},
                                                          test_first=str(dates[store["tgt_h1"][0]]), test_last=str(dates[store["tgt_h1"][-1]]))))
    msg = []
    for h in P.HZ:
        obs = store[f"obs_h{h}"]
        r = lambda v, l="ANN": float(np.sqrt(np.mean((store[f"pred_h{h}_{v}-{l}"] - obs) ** 2)))  # noqa: E731
        l0 = learners[0]
        msg.append(f"h={h} [{l0}] Raw {r('Raw', l0):.2f}  Raw+P {100 * (r('Raw+P', l0) / r('Raw', l0) - 1):+.1f}%  AVKF+P vs Raw+P {100 * (r('AVKF+P', l0) / r('Raw+P', l0) - 1):+.1f}%")
    print(f"[{tag}:{sid}] bitti {(time.time() - t0) / 60:.1f} dk | yagis {m0}..{m1} | egitim/dogr/test (h=1) {info[1]} | test {dates[store['tgt_h1'][0]]}..{dates[store['tgt_h1'][-1]]} | " + " ; ".join(msg), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yagis", required=True)
    ap.add_argument("--learners", default="ANN,SVR,GPR")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    for tag, Sd in S.SETS.items():
        for sid in Sd["sites"]:
            if a.only and a.only != f"{tag}:{sid}":
                continue
            if not (Path(a.yagis) / f"yagis_{sid}.csv").exists():
                print(f"[{tag}:{sid}] yagis dosyasi yok, atlandi", flush=True)
                continue
            run_site(tag, sid, a.yagis, tuple(a.learners.split(",")))
    print("YAGIS_BITTI", flush=True)
