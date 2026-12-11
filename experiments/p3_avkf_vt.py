# -*- coding: utf-8 -*-
"""
AVKF-VT: AVKF gurultu parametrelerinin dogrulama donemi tahmin hatasiyla secilmesi.

Aday ailesi ve secim olcutu, AVKF-VT'nin hicbir test sonucuna bakilmadan ONCE sabitlendi (bu dosyanin ilk surumu, 8 aday):
  ML                   gonderilen surum: kisitsiz ML, R >= 1e-8
  R=1e-5 ... R=1e-2    gozlem varyansi R sabit, kalan parametreler kosullu ML (profil olabilirlik)
  qs=1e-5, 1e-7, 1e-9  egim gurultusu sabit (trend bant genisligi kisiti), kalan parametreler kosullu ML
Secim olcutu (pencereli VKF taban cizgisindeki ile ayni): Ridge(alpha=10), egitim kokenlerinde uyum, dogrulama kokenlerinde ln Q RMSE,
h = 1, 3, 7 ortalamasi. Girdi ogrenicinin gorecegi girdidir: 4 bilesen x 5 gecikme + sin/cos(DOY) + AVKF-SS h-adim tahmini.
Test verisi secimde KULLANILMAZ. Ridge test RMSE'si yalniz duyarlilik tablosu icin kaydedilir.

  python p3_avkf_vt.py --stage sec   --tag ana    --site 02177000=<klasor> ...
  python p3_avkf_vt.py --stage ogren --tag ana    --site 02177000=<klasor> ...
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
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_avkf_vs_cavkf as P  # noqa: E402

A, C = P.A, P.C
import avkf_fast  # noqa: E402
from avkf import VKFState  # noqa: E402

HZ = P.HZ
VT = P.OUT / "vt"

# ---- ONCEDEN SABITLENEN ADAY AILESI (degistirilmeyecek) -----------------------------------------------------
CANDS = [("ML", {}),
         ("R=1e-5", {"R": 1e-5}), ("R=1e-4", {"R": 1e-4}), ("R=1e-3", {"R": 1e-3}), ("R=1e-2", {"R": 1e-2}),
         ("qs=1e-5", {"q_slope": 1e-5}), ("qs=1e-7", {"q_slope": 1e-7}), ("qs=1e-9", {"q_slope": 1e-9})]
RIDGE_ALPHA = 10.0


def ml_params_path(tag, sid):
    if tag == "ana":
        return P.PARAMS / f"avkf_{sid}.json"
    return P.OUT / tag / f"avkf_params_{sid}.json"


def _fit_cand(name, fix, yf, cache: Path, ml_path: Path):
    if cache.exists():
        return name, json.loads(cache.read_text())
    if not fix and ml_path.exists():
        p = json.loads(ml_path.read_text())
        p = {k: p[k] for k in ("q_slope", "q_env", "q_u", "R", "phi", "rho", "nll", "n") if k in p}
        p["fit_s"] = None
    else:
        t0 = time.time()
        r = avkf_fast.fit_fast(yf, A.AVKF_FREQS, burn=60, fix=fix or None, verbose=False)
        p = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
        p["fit_s"] = time.time() - t0
    if "nll" not in p or p["nll"] is None:
        p["nll"] = float(avkf_fast.nll(yf, A.AVKF_FREQS, p, burn=60))
        p["n"] = int(yf.size - 60)
    cache.write_text(json.dumps(p, indent=1))
    return name, p


def _run_filter(p, y):
    m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
    run = m.filter(y, horizons=A.HORIZONS)
    return run["comps"], {h: run["forecasts"][h] for h in HZ}


def _features(comps, fcs, dates, origins, h):
    feat = np.vstack([A.lag_feats(comps[t - 13: t + 1]) for t in origins])
    tgt = origins + h
    X0 = np.hstack([feat, A.season(dates, tgt)])
    return X0, np.hstack([X0, fcs[h][origins][:, None]])


def select(tag, sid, resdir, n_jobs=2):
    out = VT / tag
    out.mkdir(parents=True, exist_ok=True)
    sel_f = out / f"sec_{sid}.json"
    if sel_f.exists():
        print(f"[{tag}:{sid}] secim hazir -> {json.loads(sel_f.read_text())['chosen']}", flush=True)
        return
    z = np.load(Path(resdir) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    y = np.log(q)
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    yf = y[max(0, vs - A.AVKF_FIT_DAYS): vs]
    t0 = time.time()
    fits = Parallel(n_jobs=n_jobs)(delayed(_fit_cand)(n, f, yf, out / f"aday_{sid}_{n.replace('=', '')}.json", ml_params_path(tag, sid))
                                   for n, f in CANDS)
    nll_ml = dict(fits)["ML"]["nll"]
    rows, runs = [], {}
    for name, p in fits:
        comps, fcs = _run_filter(p, y)
        runs[name] = (comps, fcs)
        sd = comps[60:vs].std(axis=0)
        val, tst = [], {}
        for h in HZ:
            tgt = origins + h
            tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
            _, X = _features(comps, fcs, dates, origins, h)
            reg = Ridge(alpha=RIDGE_ALPHA).fit(X[tr_m], y[tgt[tr_m]])
            val.append(float(np.sqrt(np.mean((reg.predict(X[va_m]) - y[tgt[va_m]]) ** 2))))
            # yalniz duyarlilik tablosu icin (secimde kullanilmaz):
            tst[h] = float(np.sqrt(np.mean((np.exp(reg.predict(X[te_m])) - q[tgt[te_m]]) ** 2)))
        rows.append(dict(cand=name, q_slope=p["q_slope"], q_env=list(np.atleast_1d(p["q_env"]).astype(float)), q_u=p["q_u"], R=p["R"],
                         phi=p["phi"], rho=p["rho"], nll=p["nll"], dnll=p["nll"] - nll_ml, n_fit=p.get("n"), fit_s=p.get("fit_s"),
                         comp_sd=[float(v) for v in sd], val_h=val, val_score=float(np.mean(val)), ridge_test_rmse={str(k): v for k, v in tst.items()}))
    chosen = min(rows, key=lambda r: r["val_score"])["cand"]
    comps, fcs = runs[chosen]
    np.savez_compressed(out / f"run_{sid}.npz", comps=comps, **{f"fc{h}": fcs[h] for h in HZ})
    sel_f.write_text(json.dumps(dict(site=sid, tag=tag, chosen=chosen, rows=rows), indent=1))
    print(f"[{tag}:{sid}] secim {(time.time() - t0) / 60:.1f} dk -> {chosen}", flush=True)
    for r in rows:
        print(f"   {r['cand']:8s} dNLL {r['dnll']:9.1f}  R {r['R']:.1e} qs {r['q_slope']:.1e} qu {r['q_u']:.1e} qenv {r['q_env'][0]:.1e},{r['q_env'][1]:.1e} "
              f"phi {r['phi']:.3f} rho {r['rho']:.3f} | bilesen std {np.array2string(np.asarray(r['comp_sd']), precision=3)} | dogr {r['val_score']:.5f}"
              f"{'  <== secilen' if r['cand'] == chosen else ''}", flush=True)


def learn(tag, sid, resdir, n_jobs=2):
    out = VT / tag
    pf = out / f"preds_{sid}.npz"
    if pf.exists():
        print(f"[{tag}:{sid}] ogrenici hazir", flush=True)
        return
    t_all = time.time()
    sel = json.loads((out / f"sec_{sid}.json").read_text())
    if sel["chosen"] == "ML":
        # Secilen aday gonderilen ML parametreleri: ozellikler AVKF ile ayni, ogrenici belirlenimci; tahminler kopyalanir.
        src = (P.OUT / f"preds_{sid}.npz") if tag == "ana" else (P.OUT / tag / f"preds_{sid}.npz")
        zs = np.load(src, allow_pickle=True)
        store = {}
        for h in HZ:
            for l in ("ANN", "SVR", "GPR"):
                store[f"pred_h{h}_AVKF-VT+SS-{l}"] = zs[f"pred_h{h}_AVKF+SS-{l}"]
                store[f"pred_h{h}_AVKF-VT-{l}"] = zs[f"pred_h{h}_AVKF-{l}"]
        np.savez_compressed(pf, **store, meta=json.dumps(dict(site=sid, tag=tag, chosen="ML", copied_from_avkf=True)))
        print(f"[{tag}:{sid}] secilen ML: AVKF tahminleri kopyalandi", flush=True)
        return
    z = np.load(Path(resdir) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float)
    y = np.log(q)
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    zr = np.load(out / f"run_{sid}.npz")
    comps, fcs = zr["comps"], {h: zr[f"fc{h}"] for h in HZ}
    jobs = []
    for h in HZ:
        tgt = origins + h
        tr_m, va_m, te_m = tgt < vs, (tgt >= vs) & (tgt < ts), tgt >= ts
        assert np.allclose(q[tgt[te_m]], z[f"obs_h{h}"]), "obs uyusmuyor"
        X0, Xss = _features(comps, fcs, dates, origins, h)
        yt = y[tgt]
        for lrn in ("ANN", "SVR", "GPR"):
            jobs.append((h, "AVKF-VT+SS", lrn, Xss, yt, tr_m, va_m, te_m, None, origins))
            jobs.append((h, "AVKF-VT", lrn, X0, yt, tr_m, va_m, te_m, None, origins))
    res = Parallel(n_jobs=n_jobs)(delayed(P.task)(*j) for j in jobs)
    store = {f"pred_h{h}_{v}-{l}": pred for h, v, l, pred, mode, dt in res}
    secs = {f"{h}|{v}|{l}": round(dt, 1) for h, v, l, pred, mode, dt in res}
    np.savez_compressed(pf, **store, meta=json.dumps(dict(site=sid, tag=tag, chosen=sel["chosen"], learner_s=secs)))
    for h, v, l, pred, mode, dt in res:
        obs = z[f"obs_h{h}"]
        rm = float(np.sqrt(np.mean((pred - obs) ** 2)))
        rr = float(np.sqrt(np.mean((z[f"pred_h{h}_{l}"] - obs) ** 2)))
        print(f"  [{tag}:{sid}] h={h} {l:3s} {v:10s} RMSE {rm:9.3f}  Raw {rr:9.3f}", flush=True)
    print(f"[{tag}:{sid}] ogrenici bitti {(time.time() - t_all) / 60:.1f} dk (secilen {sel['chosen']})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("sec", "ogren"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--site", action="append", required=True, help="id=klasor")
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    for s in a.site:
        sid, d = s.split("=", 1)
        (select if a.stage == "sec" else learn)(a.tag, sid, d, a.n_jobs)
