# -*- coding: utf-8 -*-
"""Eksik veri, DOLDURMA YOK: toplam ufuk (h+g) icin ayrica egitilmis AVKF ANN (bilesenler son olcum gunu t-g'deki filtre durumundan).
Ayni protokol ve hucreler (p3_yapisal.py); karsilastirma: ayrica egitilmis ham ANN (kayitli) ve AVKF-SS (h+g adim, ogrenici yok)."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_yapisal as Y
P, S, A = Y.P, Y.S, Y.A


def run_site(tag, sid):
    t0 = time.time()
    Sd = S.SETS[tag]
    pre = P.OUT if tag == "ana" else P.OUT / tag
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    dates = np.array(z["dates"], dtype="datetime64[D]")
    q = np.asarray(z["q"], dtype=float); y = np.log(q); N = y.size
    vs, ts = int(z["val_start"]), int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    p = json.loads(((P.PARAMS / f"avkf_{sid}.json") if tag == "ana" else (pre / f"avkf_params_{sid}.json")).read_text())
    X, _, F = Y.kalman(p, y, N + 1)
    prop = Y.propagate(X, F, 14)
    pm = {j: prop[j].sum(1) for j in range(15)}
    keep = [int(k) for k in np.load(pre / f"preds_clean_{sid}.npz", allow_pickle=True)["keep"]]
    rows = []
    for h in Y.HZ:
        tgt = origins + h
        te = tgt >= ts
        T = tgt[te]; obs = q[T]
        for g in Y.GAPS:
            L = h + g
            ok = origins + L < N
            o = origins[ok]; tgtL = o + L
            trL, vaL = tgtL < vs, (tgtL >= vs) & (tgtL < ts)
            Xd = np.hstack([Y.avkf_feat(prop, keep, o, 0), A.season(dates, tgtL), pm[L][o][:, None]])
            Xd_te = np.hstack([Y.avkf_feat(prop, keep, T - L, 0), A.season(dates, T), pm[L][T - L][:, None]])
            pa = np.exp(Y.ann(Xd[trL], y[tgtL][trL], Xd[vaL], y[tgtL][vaL], Xd_te))
            Xr = np.hstack([Y.raw_feat(y, o, 0), A.season(dates, tgtL)])
            Xr_te = np.hstack([Y.raw_feat(y, T - L, 0), A.season(dates, T)])
            pr = np.exp(Y.ann(Xr[trL], y[tgtL][trL], Xr[vaL], y[tgtL][vaL], Xr_te))
            dm, pv = A.diebold_mariano(pa - obs, pr - obs, L)
            rows.append(dict(set=tag, site=sid, horizon=h, gap=g, RMSE_avkf_ded=Y.rmse(pa, obs), RMSE_raw_ded_check=Y.rmse(pr, obs), DM_avkfded_vs_rawded=dm, p_avkfded_vs_rawded=pv))
    print(f"[{tag}:{sid}] bitti {(time.time() - t0) / 60:.1f} dk", flush=True)
    return rows


if __name__ == "__main__":
    res = Parallel(n_jobs=2)(delayed(run_site)(tag, sid) for tag, Sd in S.SETS.items() for sid in Sd["sites"])
    new = {(r["set"], r["site"], str(r["horizon"]), str(r["gap"])): r for rr in res for r in rr}
    G = list(csv.DictReader(open(Y.OUT / "tablo_eksik_veri.csv", encoding="utf-8")))
    mx = 0.0
    for r in G:
        n = new[(r["set"], r["site"], r["horizon"], r["gap"])]
        mx = max(mx, abs(n["RMSE_raw_ded_check"] / float(r["RMSE_raw_ded"]) - 1))
        r["RMSE_avkf_ded"] = n["RMSE_avkf_ded"]; r["DM_avkfded_vs_rawded"] = n["DM_avkfded_vs_rawded"]; r["p_avkfded_vs_rawded"] = n["p_avkfded_vs_rawded"]
    with open(Y.OUT / "tablo_eksik_veri_v2.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(G[0].keys())); w.writeheader(); w.writerows(G)
    f = lambda r, k: float(r[k])
    L = [f"Denetim: ayrica egitilmis ham ANN yeniden uretildi, kayitli degerle en buyuk goreli fark {mx:.1e}",
         "DOLDURMA YOK. Eksiksiz veriyle calisan ham ANN'e gore RMSE artisi % (13 istasyon-donem medyani) ve AVKF ayri egitilmis vs ham ayri egitilmis:",
         "ufuk kesinti | ham ayri egitilmis | AVKF ayri egitilmis | AVKF-SS (ogrenici yok) | AVKF-ham farki medyan %, AVKF dusuk, DM iyi/kotu"]
    for h in ("1", "3", "7"):
        for g in ("1", "3", "7"):
            d = [r for r in G if r["horizon"] == h and r["gap"] == g]
            v = np.array([100 * (f(r, "RMSE_avkf_ded") / f(r, "RMSE_raw_ded") - 1) for r in d])
            L.append(f"  {h}    {g}     | {np.median([100 * (f(r, 'RMSE_raw_ded') / f(r, 'RMSE_raw_complete') - 1) for r in d]):+7.1f} | {np.median([100 * (f(r, 'RMSE_avkf_ded') / f(r, 'RMSE_raw_complete') - 1) for r in d]):+7.1f} | "
                     f"{np.median([100 * (f(r, 'RMSE_ss_gap') / f(r, 'RMSE_raw_complete') - 1) for r in d]):+7.1f} | {np.median(v):+6.2f}  {int((v < 0).sum())}/13  "
                     f"{sum(1 for r in d if f(r, 'p_avkfded_vs_rawded') < 0.05 and f(r, 'DM_avkfded_vs_rawded') < 0)}/{sum(1 for r in d if f(r, 'p_avkfded_vs_rawded') < 0.05 and f(r, 'DM_avkfded_vs_rawded') > 0)}")
    v = np.array([100 * (f(r, "RMSE_avkf_ded") / f(r, "RMSE_raw_ded") - 1) for r in G]); s = np.array([100 * (f(r, "RMSE_ss_gap") / f(r, "RMSE_raw_ded") - 1) for r in G])
    L.append(f"117 hucre: AVKF ayri egitilmis vs ham ayri egitilmis medyan {np.median(v):+.2f} % [{np.percentile(v, 25):+.2f}, {np.percentile(v, 75):+.2f}], AVKF dusuk {int((v < 0).sum())}/117, "
             f"DM iyi/kotu {sum(1 for r in G if f(r, 'p_avkfded_vs_rawded') < 0.05 and f(r, 'DM_avkfded_vs_rawded') < 0)}/{sum(1 for r in G if f(r, 'p_avkfded_vs_rawded') < 0.05 and f(r, 'DM_avkfded_vs_rawded') > 0)}")
    L.append(f"117 hucre: AVKF-SS (ogrenici yok) vs ham ayri egitilmis medyan {np.median(s):+.2f} %, AVKF-SS dusuk {int((s < 0).sum())}/117")
    txt = "\n".join(L); (Y.OUT / "ozet_eksik_veri_doldurmasiz.txt").write_text(txt, encoding="utf-8"); print(txt)
