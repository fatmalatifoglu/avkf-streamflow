# -*- coding: utf-8 -*-
"""
Gonderilen AVKF ile C-AVKF'nin dogrudan karsilastirmasi, ayni protokolde.

  * Ayni kokenler, ayni egitim/dogrulama/test gunleri, ayni ogrenici kodu (coklu_istasyon_deney.fit_predict_tuned:
    ANN 3'lu topluluk, SVR genis izgara, ARD-GPR).
  * AVKF: gonderilen filtre (avkf.VKFState), parametreler paket 1'deki params/avkf_<id>.json (egitim-oncesi 15 yilda ML ile uyumlu).
    Girdi: dort bilesenin (seviye, yillik, yarim yillik, AR artigi) 1,2,3,7,14 gecikmesi + sin/cos(DOY).
  * Uc AVKF varyanti:
      AVKF+SS   makaledeki gibi: ek olarak AVKF-SS tahmini (hedef ufku icin) de girdi
      AVKF      SS girdisi olmadan (C-AVKF ve diger ayristirmalarla ayni girdi duzeni)
      AVKF-Sel  SS yok, ama C-AVKF ile ayni dogrulama-secimli hedef tabani (direct / seasonal / slow)
  * Cikti: results/preds_<id>.npz (test tahminleri, debi uzayi)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

SP = Path(__import__("os").environ.get("AVKF_HOME") or Path(__file__).resolve().parents[1])
ROOT = SP / "core"
RES = SP / "stage1" / "ana"
PARAMS = SP / "stage1" / "params"
OUT = SP / "results"
for p in (ROOT, ROOT / "akim_gunluk", ROOT / "revizyon_v2"):
    sys.path.insert(0, str(p))

import akim_tahmin as A  # noqa: E402
import coklu_istasyon_deney as C  # noqa: E402
from avkf import VKFState  # noqa: E402
from ravkf import build_cavkf_state_features, select_ravkf_on_val  # noqa: E402

SITES = ["02177000", "06191500", "13317000", "06934500", "01554000"]
HZ = (1, 3, 7)
VARIANTS = ("AVKF+SS", "AVKF", "AVKF-Sel")


def load_station(sid):
    z = np.load(RES / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    return z, dates, q, np.log(q), int(z["val_start"]), int(z["test_start"]), np.asarray(z["origins"]).astype(int)


def avkf_features(sid, y, origins, val_start):
    cache = OUT / f"avkf_run_{sid}.npz"
    p = json.loads((PARAMS / f"avkf_{sid}.json").read_text())
    if cache.exists():
        zc = np.load(cache)
        comps, fcs = zc["comps"], {h: zc[f"fc{h}"] for h in HZ}
    else:
        m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"]), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
        t0 = time.time()
        run = m.filter(y, horizons=A.HORIZONS)
        print(f"  [{sid}] AVKF filtresi {time.time() - t0:.0f} s  R={p['R']:.2g} q_env={np.asarray(p['q_env'])}", flush=True)
        comps, fcs = run["comps"], run["forecasts"]
        np.savez(cache, comps=comps, **{f"fc{h}": fcs[h] for h in HZ})
    feat = np.vstack([A.lag_feats(comps[t - 13: t + 1]) for t in origins])
    return feat, fcs


def task(h, variant, lrn, X, yt, tr_m, va_m, te_m, rav_run, origins):
    t1 = time.time()
    mode = "direct"
    if variant == "AVKF-Sel":
        base = C.select_cavkf_target_mode(lrn, X, yt, rav_run, origins, h, tr_m, va_m)
        if np.array_equal(base, np.zeros(origins.size)):
            mode = "direct"
        elif np.array_equal(base, rav_run["fc_seas"][h][origins]):
            mode = "seasonal"
        else:
            mode = "slow"
    else:
        base = np.zeros(origins.size)
    ytar = yt - base
    p_te, _, info = C.fit_predict_tuned(lrn, X[tr_m], ytar[tr_m], X[va_m], ytar[va_m], X[te_m], base_va=base[va_m])
    return h, variant, lrn, np.exp(base[te_m] + p_te), mode, time.time() - t1


def verify(sid="02177000"):
    """Harness'in kayitli Raw-ANN ve C-AVKF-ANN tahminlerini bire bir uretip uretmedigini dener."""
    z, dates, q, y, vs, ts, origins = load_station(sid)
    LAGS = C.LAGS
    feat_raw = np.vstack([[y[t - lag + 1] for lag in LAGS] for t in origins])
    _, rav_run = select_ravkf_on_val(y, vs, ts, origins, horizons=C.HORIZONS)
    feat_c = build_cavkf_state_features(y, rav_run, origins)
    for h in (1,):
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        seas = A.season(dates, tgt)
        yt = y[tgt]
        obs = q[tgt[te_m]]
        assert np.allclose(obs, z[f"obs_h{h}"]), "obs uyusmuyor"
        X = np.hstack([feat_raw, seas])
        p_te, _, _ = C.fit_predict_tuned("ANN", X[tr_m], yt[tr_m], X[va_m], yt[va_m], X[te_m])
        d = float(np.max(np.abs(np.exp(p_te) - z[f"pred_h{h}_ANN"]) / z[f"pred_h{h}_ANN"]))
        print(f"verify {sid} h={h} Raw-ANN        max goreli fark {d:.2e}", flush=True)
        Xc = np.hstack([feat_c, seas])
        base = C.select_cavkf_target_mode("ANN", Xc, yt, rav_run, origins, h, tr_m, va_m)
        ytar = yt - base
        p_te, _, _ = C.fit_predict_tuned("ANN", Xc[tr_m], ytar[tr_m], Xc[va_m], ytar[va_m], Xc[te_m], base_va=base[va_m])
        d = float(np.max(np.abs(np.exp(base[te_m] + p_te) - z[f"pred_h{h}_C-AVKF-ANN"]) / z[f"pred_h{h}_C-AVKF-ANN"]))
        print(f"verify {sid} h={h} C-AVKF-ANN     max goreli fark {d:.2e}", flush=True)


def run_station(sid, learners, n_jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    pf = OUT / f"preds_{sid}.npz"
    if pf.exists():
        print(f"[{sid}] hazir, atlandi", flush=True)
        return
    t0 = time.time()
    z, dates, q, y, vs, ts, origins = load_station(sid)
    feat, fcs = avkf_features(sid, y, origins, vs)
    _, rav_run = select_ravkf_on_val(y, vs, ts, origins, horizons=C.HORIZONS)
    jobs = []
    for h in HZ:
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        seas = A.season(dates, tgt)
        yt = y[tgt]
        assert np.allclose(q[tgt[te_m]], z[f"obs_h{h}"]), "obs uyusmuyor"
        X0 = np.hstack([feat, seas])
        Xss = np.hstack([X0, fcs[h][origins][:, None]])
        for lrn in learners:
            jobs.append((h, "AVKF+SS", lrn, Xss, yt, tr_m, va_m, te_m, rav_run, origins))
            jobs.append((h, "AVKF", lrn, X0, yt, tr_m, va_m, te_m, rav_run, origins))
            jobs.append((h, "AVKF-Sel", lrn, X0, yt, tr_m, va_m, te_m, rav_run, origins))
    print(f"[{sid}] {len(jobs)} gorev, ozellikler {feat.shape}", flush=True)
    store, modes, secs = {}, {}, {}
    res = Parallel(n_jobs=n_jobs)(delayed(task)(*j) for j in jobs)
    for h, variant, lrn, pred, mode, dt in res:
        store[f"pred_h{h}_{variant}-{lrn}"] = pred
        modes[f"{h}|{lrn}"] = mode
        secs[f"{h}|{variant}|{lrn}"] = round(dt, 1)
        obs = z[f"obs_h{h}"]
        rm = float(np.sqrt(np.mean((pred - obs) ** 2)))
        rc = float(np.sqrt(np.mean((z[f"pred_h{h}_C-AVKF-{lrn}"] - obs) ** 2)))
        rr = float(np.sqrt(np.mean((z[f"pred_h{h}_{lrn}"] - obs) ** 2)))
        print(f"  [{sid}] h={h} {lrn:3s} {variant:9s} RMSE {rm:9.3f}  C-AVKF {rc:9.3f}  Raw {rr:9.3f}  ({dt:.0f}s){'  mod=' + mode if variant == 'AVKF-Sel' else ''}", flush=True)
    np.savez_compressed(pf, **store, modes=json.dumps(modes), secs=json.dumps(secs))
    print(f"[{sid}] bitti {(time.time() - t0) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--stations", default=",".join(SITES))
    ap.add_argument("--learners", default="ANN,SVR,GPR")
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.verify:
        verify()
    else:
        for s in a.stations.split(","):
            run_station(s, tuple(a.learners.split(",")), a.n_jobs)
