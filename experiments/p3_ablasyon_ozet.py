# -*- coding: utf-8 -*-
"""Ablasyon ve tohum tekrari ozetleri (secilen AVKF surumu, ANN, ana kume). Ciktilar: tablo_avkf_ablasyon.csv, tablo_avkf_tohum.csv, ozet_avkf_ablasyon_tohum.txt"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P  # noqa: E402
import p3_analiz_set as S  # noqa: E402

A, C = P.A, P.C
OUT = P.OUT
VAR = [("noSS", "No state-space forecast input"), ("noSeason", "No sin/cos day-of-year terms"), ("noLevel", "No level component"),
       ("noAnnual", "No annual harmonic"), ("noSemi", "No semi-annual harmonic"), ("noHarm", "No harmonics"),
       ("SSonly", "State-space forecast + day-of-year only"), ("Raw+SS", "Raw lags + state-space forecast"),
       ("Submitted", "With the constant residual (as submitted)")]
REF = [("Raw", "Raw lags"), ("HarmReg", "Harmonic regression")]


def rmse(p, o):
    return float(np.sqrt(np.mean((p - o) ** 2)))


def main():
    rows, seeds, L = [], [], []
    for sid in S.MAIN5:
        f = OUT / "ablasyon" / f"preds_{sid}.npz"
        if not f.exists():
            continue
        za = np.load(f, allow_pickle=True)
        z = np.load(P.RES / f"istasyon_{sid}.npz", allow_pickle=True)
        zp = np.load(OUT / f"preds_{sid}.npz", allow_pickle=True)
        for h in S.HZ:
            obs = z[f"obs_h{h}"]
            full = za[f"abl_h{h}_Full"]
            rf = rmse(full, obs)
            preds = {k: za[f"abl_h{h}_{k}"] for k, _ in VAR if k != "Submitted"}
            preds["Submitted"] = zp[f"pred_h{h}_AVKF+SS-ANN"]
            preds["Raw"] = z[f"pred_h{h}_ANN"]
            preds["HarmReg"] = z[f"pred_h{h}_HarmReg-ANN"]
            rows.append(dict(site=sid, station=S.NAMES[sid], horizon=h, variant="Full", label="Full AVKF input", kind="full", RMSE=rf, pct_vs_full=0.0, DM=0.0, p=1.0))
            for (k, lab), kind in [(v, "abl") for v in VAR] + [(r, "ref") for r in REF]:
                dm, p = A.diebold_mariano(preds[k] - obs, full - obs, h)
                rows.append(dict(site=sid, station=S.NAMES[sid], horizon=h, variant=k, label=lab, kind=kind, RMSE=rmse(preds[k], obs),
                                 pct_vs_full=100 * (rmse(preds[k], obs) / rf - 1), DM=dm, p=p))
            # ---- tohumlar
            sr, sf = za[f"seed_h{h}_Raw"], za[f"seed_h{h}_Full"]
            rr = np.array([rmse(x, obs) for x in sr]); rfv = np.array([rmse(x, obs) for x in sf])
            er, ef = sr.mean(0), sf.mean(0)
            dm, p = A.diebold_mariano(ef - obs, er - obs, h)
            seeds.append(dict(site=sid, station=S.NAMES[sid], horizon=h, n_seeds=int(sr.shape[0]),
                              RMSE_mean_Raw=float(rr.mean()), RMSE_sd_Raw=float(rr.std(ddof=1)), RMSE_mean_AVKF=float(rfv.mean()), RMSE_sd_AVKF=float(rfv.std(ddof=1)),
                              mean_change_pct=float(100 * (rfv.mean() / rr.mean() - 1)), frac_seeds_AVKF_below_Raw=float(np.mean(rfv < rr)),
                              RMSE_ens_Raw=rmse(er, obs), RMSE_ens_AVKF=rmse(ef, obs), ens_change_pct=100 * (rmse(ef, obs) / rmse(er, obs) - 1), DM_ens=dm, p_ens=p,
                              single_run_Raw=rmse(z[f"pred_h{h}_ANN"], obs), single_run_AVKF=rf))
    for name, rr_ in (("tablo_avkf_ablasyon.csv", rows), ("tablo_avkf_tohum.csv", seeds)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr_[0].keys()))
            w.writeheader()
            w.writerows(rr_)
    n = len({(r["site"], r["horizon"]) for r in rows})
    L.append(f"ABLASYON (ANN, tohum 42, {n} vaka = 5 istasyon x 3 ufuk). RMSE degisimi tam AVKF girdisine gore %, pozitif = ablasyon daha kotu.")
    L.append(f"{'varyant':46s} medyan   [min, max]        kotu/toplam  DM p<0.05 (ablasyon kotu / iyi)   h=1    h=3    h=7 (medyan)")
    for (k, lab) in VAR + REF:
        d = [r for r in rows if r["variant"] == k]
        v = np.array([r["pct_vs_full"] for r in d])
        w = sum(1 for r in d if r["p"] < 0.05 and r["DM"] > 0); b = sum(1 for r in d if r["p"] < 0.05 and r["DM"] < 0)
        ph = "  ".join(f"{np.median([r['pct_vs_full'] for r in d if r['horizon'] == h]):+6.2f}" for h in S.HZ)
        L.append(f"{lab:46s} {np.median(v):+6.2f}  [{v.min():+6.2f}, {v.max():+6.2f}]   {int((v > 0).sum()):2d}/{v.size}       {w}/{b}                          {ph}")
    L.append("")
    L.append("TOHUM TEKRARI (ANN, 10 tohum, her biri 3 uyeli topluluk). ort (SS) = tohumlar arasi ortalama ve standart sapma.")
    L.append(f"{'istasyon':12s} h | Raw ort (SS)          AVKF ort (SS)         ort fark %  AVKF<Raw tohum orani | 10 tohum toplulugu: fark %  DM p")
    for r in seeds:
        L.append(f"{r['station']:12s} {r['horizon']} | {r['RMSE_mean_Raw']:9.3f} ({r['RMSE_sd_Raw']:6.3f})   {r['RMSE_mean_AVKF']:9.3f} ({r['RMSE_sd_AVKF']:6.3f})   "
                 f"{r['mean_change_pct']:+6.2f}      {r['frac_seeds_AVKF_below_Raw']:.1f}                  | {r['ens_change_pct']:+6.2f}   {r['p_ens']:.3f}")
    mc = np.array([r["mean_change_pct"] for r in seeds]); ec = np.array([r["ens_change_pct"] for r in seeds])
    cv_r = np.array([100 * r["RMSE_sd_Raw"] / r["RMSE_mean_Raw"] for r in seeds]); cv_a = np.array([100 * r["RMSE_sd_AVKF"] / r["RMSE_mean_AVKF"] for r in seeds])
    ratio = np.array([max(r["RMSE_sd_Raw"], r["RMSE_sd_AVKF"]) / max(abs(r["RMSE_mean_AVKF"] - r["RMSE_mean_Raw"]), 1e-12) for r in seeds])
    sig_b = sum(1 for r in seeds if r["p_ens"] < 0.05 and r["DM_ens"] < 0); sig_w = sum(1 for r in seeds if r["p_ens"] < 0.05 and r["DM_ens"] > 0)
    L.append("")
    L.append(f"Tohum ortalamasinda AVKF - Raw farki: medyan {np.median(mc):+.2f} % [min {mc.min():+.2f}, max {mc.max():+.2f}]; AVKF ortalamasi dusuk olan vaka {int((mc < 0).sum())}/{mc.size}")
    L.append(f"10 tohum toplulugunda fark: medyan {np.median(ec):+.2f} % [min {ec.min():+.2f}, max {ec.max():+.2f}]; DM p<0.05 AVKF iyi/kotu {sig_b}/{sig_w}")
    L.append(f"Tohumlar arasi degisim katsayisi (SS/ort, %): Raw medyan {np.median(cv_r):.2f} (en cok {cv_r.max():.2f}), AVKF medyan {np.median(cv_a):.2f} (en cok {cv_a.max():.2f})")
    L.append(f"Tohum SS'si / |ortalama fark| orani: medyan {np.median(ratio):.2f}; 1'den buyuk olan vaka {int((ratio > 1).sum())}/{ratio.size} (fark tohum gurultusu mertebesinde)")
    txt = "\n".join(L)
    (OUT / "ozet_avkf_ablasyon_tohum.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
