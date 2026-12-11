# -*- coding: utf-8 -*-
"""
Kontrol: AVKF girdisine ham gecikmeler de eklenirse (AVKF+Raw). Girdi: tutulan bilesenler x 5 gecikme + ham ln Q x 5 gecikme + sin/cos(DOY) + AVKF-SS tahmini.
Bilesen kurali secilen surumle ayni (egitim std < seviye std'sinin %1'i olan bilesen verilmez). Uc kume, uc ogrenici, ayni ogrenici kodu ve tohum.
Not: seviye + harmonikler (+ artik) = gozlenen ln Q oldugundan ham gecikmeler bilesen gecikmelerinin dogrusal birlesimidir; yeni bilgi eklenmez.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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
THR = 0.01


def run_site(tag, sid, n_jobs=2):
    Sd = S.SETS[tag]
    out = P.OUT if tag == "ana" else P.OUT / tag
    pf = out / f"preds_plusraw_{sid}.npz"
    if pf.exists():
        print(f"[{tag}:{sid}] hazir", flush=True)
        return
    t0 = time.time()
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    y = np.log(q)
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    pj = (P.PARAMS / f"avkf_{sid}.json") if tag == "ana" else (out / f"avkf_params_{sid}.json")
    p = json.loads(pj.read_text())
    m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
    run = m.filter(y, horizons=A.HORIZONS)
    comps = run["comps"]
    sd = comps[60:vs].std(axis=0)
    keep = [k for k in range(comps.shape[1]) if sd[k] >= THR * sd[0]]
    zk = np.load(out / f"preds_clean_{sid}.npz", allow_pickle=True)
    assert [int(k) for k in zk["keep"]] == keep, "tutulan bilesenler secilen surumle ayni olmali"
    feat = np.vstack([np.concatenate([comps[t - lag + 1, keep] for lag in A.LAGS]) for t in origins])
    raw = np.vstack([[y[t - lag + 1] for lag in A.LAGS] for t in origins])
    jobs = []
    for h in P.HZ:
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        assert np.allclose(q[tgt[te_m]], z[f"obs_h{h}"]), "obs uyusmuyor"
        X = np.hstack([feat, raw, A.season(dates, tgt), run["forecasts"][h][origins][:, None]])
        for lrn in ("ANN", "SVR", "GPR"):
            jobs.append((h, "AVKF+Raw", lrn, X, y[tgt], tr_m, va_m, te_m, None, origins))
    res = Parallel(n_jobs=n_jobs)(delayed(P.task)(*j) for j in jobs)
    np.savez_compressed(pf, **{f"pred_h{h}_{v}-{l}": pred for h, v, l, pred, mode, dt in res}, keep=np.array(keep))
    for h, v, l, pred, mode, dt in res:
        obs = z[f"obs_h{h}"]
        rm = float(np.sqrt(np.mean((pred - obs) ** 2)))
        rr = float(np.sqrt(np.mean((z[f"pred_h{h}_{l}"] - obs) ** 2)))
        rc = float(np.sqrt(np.mean((zk[f"pred_h{h}_AVKF+SS-c-{l}"] - obs) ** 2)))
        print(f"  [{tag}:{sid}] h={h} {l:3s} AVKF+Raw RMSE {rm:9.3f} | Raw'a gore {100 * (rm / rr - 1):+6.2f} % | AVKF'ye gore {100 * (rm / rc - 1):+6.2f} %", flush=True)
    print(f"[{tag}:{sid}] bitti {(time.time() - t0) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    for tag, Sd in S.SETS.items():
        for sid in Sd["sites"]:
            run_site(tag, sid)
    print("PLUSRAW_BITTI", flush=True)
