# -*- coding: utf-8 -*-
"""AVKF (gonderilen) icin baska bir degerlendirme kumesi: kaydirilmis donem veya yeni havzalar.
Her istasyon icin: (1) AVKF parametreleri ML ile, dogrulama oncesi 15 yilda (avkf_fast.fit_fast), (2) nedensel filtre, (3) ANN/SVR/GPR ile
AVKF+SS (makaledeki gibi) ve AVKF (SS'siz). Koken ve bolunmeler kayitli v2 sonuc dosyalarindan alinir, boylece test gunleri aynidir.

  python p3_avkf_set.py --tag kaydir --site 02177000=<klasor> --site 06191500=<klasor> ...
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_avkf_vs_cavkf as P  # noqa: E402  (yollari ve C, A modullerini hazirlar)

A, C = P.A, P.C
import avkf_fast  # noqa: E402
from avkf import VKFState  # noqa: E402

HZ = P.HZ


def run_site(tag, sid, resdir, n_jobs):
    out = P.OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    pf = out / f"preds_{sid}.npz"
    if pf.exists():
        print(f"[{tag}:{sid}] hazir", flush=True)
        return
    t_all = time.time()
    z = np.load(Path(resdir) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    y = np.log(q)
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    # (1) ML uyumu
    pjson = out / f"avkf_params_{sid}.json"
    if pjson.exists():
        p = json.loads(pjson.read_text())
        p["q_env"] = np.asarray(p["q_env"])
        fit_s = p.pop("fit_s", None)
    else:
        yf = y[max(0, vs - A.AVKF_FIT_DAYS): vs]
        t0 = time.time()
        p = avkf_fast.fit_fast(yf, A.AVKF_FREQS, burn=60, verbose=False)
        fit_s = time.time() - t0
        pjson.write_text(json.dumps({**{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}, "fit_s": fit_s}, indent=1))
    print(f"[{tag}:{sid}] ML uyumu {fit_s:.0f} s  R={p['R']:.2g} q_env={np.array2string(np.asarray(p['q_env']), precision=2)} q_u={p['q_u']:.2g} q_slope={p['q_slope']:.3g}", flush=True)
    # (2) filtre
    m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"]), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
    t0 = time.time()
    run = m.filter(y, horizons=A.HORIZONS)
    filt_s = time.time() - t0
    feat = np.vstack([A.lag_feats(run["comps"][t - 13: t + 1]) for t in origins])
    # (3) ogrenicilar
    jobs = []
    for h in HZ:
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        assert np.allclose(q[tgt[te_m]], z[f"obs_h{h}"]), "obs uyusmuyor"
        X0 = np.hstack([feat, A.season(dates, tgt)])
        Xss = np.hstack([X0, run["forecasts"][h][origins][:, None]])
        yt = y[tgt]
        for lrn in ("ANN", "SVR", "GPR"):
            jobs.append((h, "AVKF+SS", lrn, Xss, yt, tr_m, va_m, te_m, None, origins))
            jobs.append((h, "AVKF", lrn, X0, yt, tr_m, va_m, te_m, None, origins))
    res = Parallel(n_jobs=n_jobs)(delayed(P.task)(*j) for j in jobs)
    store = {f"pred_h{h}_{v}-{l}": pred for h, v, l, pred, mode, dt in res}
    secs = {f"{h}|{v}|{l}": round(dt, 1) for h, v, l, pred, mode, dt in res}
    meta = dict(site=sid, tag=tag, n_days=int(y.size), n_origins=int(origins.size), n_test_origins=int((origins + 1 >= ts).sum()),
                ml_fit_s=fit_s, filter_s=filt_s, learner_s=secs)
    np.savez_compressed(pf, **store, meta=json.dumps(meta))
    for h, v, l, pred, mode, dt in res:
        obs = z[f"obs_h{h}"]
        rm = float(np.sqrt(np.mean((pred - obs) ** 2)))
        rr = float(np.sqrt(np.mean((z[f"pred_h{h}_{l}"] - obs) ** 2)))
        rc = float(np.sqrt(np.mean((z[f"pred_h{h}_C-AVKF-{l}"] - obs) ** 2)))
        print(f"  [{tag}:{sid}] h={h} {l:3s} {v:8s} RMSE {rm:9.3f}  Raw {rr:9.3f}  C-AVKF {rc:9.3f}", flush=True)
    print(f"[{tag}:{sid}] bitti {(time.time() - t_all) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--site", action="append", required=True, help="id=klasor")
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    for s in a.site:
        sid, d = s.split("=", 1)
        run_site(a.tag, sid, d, a.n_jobs)
