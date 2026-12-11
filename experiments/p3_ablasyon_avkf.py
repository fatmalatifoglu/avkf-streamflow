# -*- coding: utf-8 -*-
"""
Secilen AVKF surumu (sabit bilesenler cikarilmis, SS girdili) icin ANN ile (1) girdi ablasyonu, (2) tohum tekrari. Ana kume: 5 istasyon x 3 ufuk.

Ablasyon varyantlari (hepsi ayni ANN, tohum 42; "Full" kayitli AVKF-c-ANN tahminini bire bir uretmeli):
  Full            tutulan bilesenler x 5 gecikme + sin/cos(DOY) + AVKF-SS h-adim tahmini
  noSS            SS tahmini girdisi yok
  noSeason        sin/cos(DOY) yok
  noLevel         seviye bileseni yok
  noAnnual        yillik harmonik yok
  noSemi          yari yillik harmonik yok
  noHarm          iki harmonik de yok
  SSonly          yalniz sin/cos(DOY) + SS tahmini (ogrenici durum-uzayi tahminini duzeltiyor)
  Raw+SS          ham gecikmeler + sin/cos(DOY) + SS tahmini (SS girdisinin ham gecikmeye katkisi)
Tohum tekrari: Raw ve Full icin tohum = 100, 200, ..., 1000 (her biri 3 uyeli topluluk; p2_tohum.py ile ayni tohum kurali).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P  # noqa: E402

A, C = P.A, P.C
OUT = P.OUT / "ablasyon"
SEEDS = tuple(100 * s for s in range(1, 11))
VARIANTS = ("Full", "noSS", "noSeason", "noLevel", "noAnnual", "noSemi", "noHarm", "SSonly", "Raw+SS")


def fit(h, name, seed, X, yt, tr_m, va_m, te_m):
    p_te, _, _ = C.fit_predict_tuned("ANN", X[tr_m], yt[tr_m], X[va_m], yt[va_m], X[te_m], seed=seed)
    return h, name, seed, np.exp(p_te)


def lagf(comps, origins, cols):
    if not cols:
        return np.zeros((origins.size, 0))
    return np.vstack([np.concatenate([comps[t - lag + 1, cols] for lag in A.LAGS]) for t in origins])


def run_station(sid, n_jobs=2):
    OUT.mkdir(parents=True, exist_ok=True)
    pf = OUT / f"preds_{sid}.npz"
    if pf.exists():
        print(f"[{sid}] hazir", flush=True)
        return
    t0 = time.time()
    z, dates, q, y, vs, ts, origins = P.load_station(sid)
    zc = np.load(P.OUT / f"avkf_run_{sid}.npz")
    comps = zc["comps"]
    zk = np.load(P.OUT / f"preds_clean_{sid}.npz", allow_pickle=True)
    keep = [int(k) for k in zk["keep"]]
    raw = np.vstack([[y[t - lag + 1] for lag in A.LAGS] for t in origins])
    jobs = []
    for h in P.HZ:
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        seas = A.season(dates, tgt)
        ss = zc[f"fc{h}"][origins][:, None]
        yt = y[tgt]

        def feats(cols, season=True, with_ss=True):
            parts = [lagf(comps, origins, cols)] + ([seas] if season else []) + ([ss] if with_ss else [])
            return np.hstack(parts)

        X = {"Full": feats(keep), "noSS": feats(keep, with_ss=False), "noSeason": feats(keep, season=False),
             "noLevel": feats([k for k in keep if k != 0]), "noAnnual": feats([k for k in keep if k != 1]),
             "noSemi": feats([k for k in keep if k != 2]), "noHarm": feats([k for k in keep if k not in (1, 2)]),
             "SSonly": feats([]), "Raw+SS": np.hstack([raw, seas, ss]), "Raw": np.hstack([raw, seas])}
        for v in VARIANTS:
            jobs.append((h, v, 42, X[v], yt, tr_m, va_m, te_m))
        for s in SEEDS:
            jobs.append((h, "Raw", s, X["Raw"], yt, tr_m, va_m, te_m))
            jobs.append((h, "Full", s, X["Full"], yt, tr_m, va_m, te_m))
    res = Parallel(n_jobs=n_jobs)(delayed(fit)(*j) for j in jobs)
    store = {"keep": np.array(keep)}
    for h, name, seed, pred in res:
        if seed == 42:
            store[f"abl_h{h}_{name}"] = pred
    for h in P.HZ:
        for name in ("Raw", "Full"):
            store[f"seed_h{h}_{name}"] = np.vstack([p for hh, n, s, p in sorted(res, key=lambda r: r[2]) if hh == h and n == name and s != 42])
    np.savez_compressed(pf, **store)
    # denetim: Full (tohum 42) kayitli AVKF-c-ANN ile ayni olmali
    d = max(float(np.max(np.abs(store[f"abl_h{h}_Full"] - zk[f"pred_h{h}_AVKF+SS-c-ANN"]) / zk[f"pred_h{h}_AVKF+SS-c-ANN"])) for h in P.HZ)
    d2 = max(float(np.max(np.abs(store[f"abl_h{h}_noSS"] - zk[f"pred_h{h}_AVKF-c-ANN"]) / zk[f"pred_h{h}_AVKF-c-ANN"])) for h in P.HZ)
    print(f"[{sid}] bitti {(time.time() - t0) / 60:.1f} dk | tutulan bilesen {keep} | Full ile kayitli AVKF-c-ANN en buyuk goreli fark {d:.1e}, noSS icin {d2:.1e}", flush=True)


if __name__ == "__main__":
    for s in P.SITES:
        run_station(s)
