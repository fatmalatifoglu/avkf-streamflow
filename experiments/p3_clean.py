# -*- coding: utf-8 -*-
"""AVKF'nin sayisal olarak sabit kalan bilesenleri (egitim std < seviye bileseninin %1'i) cikarilarak yeniden kosulmasi (tani).
Kural yalniz egitim donemi verisini kullanir. Varyantlar: AVKF+SS-c (SS'li), AVKF-c (SS'siz)."""
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P  # noqa: E402

A = P.A
THR = 0.01


def run_station(sid):
    pf = P.OUT / f"preds_clean_{sid}.npz"
    if pf.exists():
        print(f"[{sid}] hazir", flush=True)
        return
    z, dates, q, y, vs, ts, origins = P.load_station(sid)
    zc = np.load(P.OUT / f"avkf_run_{sid}.npz")
    comps = zc["comps"]
    sd = comps[60:vs].std(axis=0)
    keep = [k for k in range(comps.shape[1]) if sd[k] >= THR * sd[0]]
    print(f"[{sid}] bilesen std {np.array2string(sd, precision=3)} -> tutulan {keep}", flush=True)
    feat = np.vstack([np.concatenate([comps[t - lag + 1, keep] for lag in A.LAGS]) for t in origins])
    jobs = []
    for h in P.HZ:
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        X0 = np.hstack([feat, A.season(dates, tgt)])
        Xss = np.hstack([X0, zc[f"fc{h}"][origins][:, None]])
        yt = y[tgt]
        for lrn in ("ANN", "SVR", "GPR"):
            jobs.append((h, "AVKF+SS-c", lrn, Xss, yt, tr_m, va_m, te_m, None, origins))
            jobs.append((h, "AVKF-c", lrn, X0, yt, tr_m, va_m, te_m, None, origins))
    res = Parallel(n_jobs=2)(delayed(P.task)(*j) for j in jobs)
    store = {f"pred_h{h}_{v}-{l}": pred for h, v, l, pred, mode, dt in res}
    np.savez_compressed(pf, **store, keep=np.array(keep))
    print(f"[{sid}] bitti", flush=True)


if __name__ == "__main__":
    for s in P.SITES:
        run_station(s)
