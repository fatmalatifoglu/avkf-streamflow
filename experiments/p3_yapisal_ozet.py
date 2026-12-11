# -*- coding: utf-8 -*-
"""Tahmin araligi ve eksik veri deneylerinin ozeti; onceden sabitlenen basari olcutlerinin degerlendirmesi."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_analiz_set as S  # noqa: E402

OUT = S.OUT / "yapisal"
LAB = {"K": "AVKF-SS Kalman (Gauss)", "KE": "AVKF-SS + ampirik", "P": "Persistence + ampirik", "R": "Ham gecikme ANN + ampirik", "A": "AVKF ANN + ampirik"}


def load(name):
    with open(OUT / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    L = []
    I = load("tablo_tahmin_araligi.csv")
    cell = lambda r: (r["set"], r["site"], r["horizon"])  # noqa: E731
    R = {cell(r): r for r in I if r["method"] == "R"}
    L.append("DENEY 1: %90 TAHMIN ARALIGI (ln Q), 39 hucre = 13 istasyon-donem x 3 ufuk")
    L.append(f"{'yontem':28s} kapsama medyan [min, max]   [0.87,0.93] icinde   genislik medyan   aralik skoru / ham ANN (medyan)   Q95 ustu kapsama medyan")
    for m in ("K", "KE", "P", "R", "A"):
        d = [r for r in I if r["method"] == m]
        cov = np.array([float(r["coverage"]) for r in d]); wid = np.array([float(r["width"]) for r in d])
        ratio = np.array([float(r["interval_score"]) / float(R[cell(r)]["interval_score"]) for r in d]); ch = np.array([float(r["coverage_Q95"]) for r in d])
        ok = int(((cov >= 0.87) & (cov <= 0.93)).sum())
        L.append(f"{LAB[m]:28s} {np.median(cov):.3f} [{cov.min():.3f}, {cov.max():.3f}]      {ok:2d}/{cov.size}               {np.median(wid):.3f}             {np.median(ratio):.3f}                              {np.median(ch):.3f}")
    L.append("  Ufka gore (kapsama medyan | aralik skoru / ham ANN medyan):")
    for m in ("K", "KE", "A"):
        s = f"    {LAB[m]:26s}"
        for h in ("1", "3", "7"):
            d = [r for r in I if r["method"] == m and r["horizon"] == h]
            s += f"  h={h}: {np.median([float(r['coverage']) for r in d]):.3f} | {np.median([float(r['interval_score']) / float(R[cell(r)]['interval_score']) for r in d]):.3f}"
        L.append(s)
    dK = [r for r in I if r["method"] == "K"]
    covK = np.array([float(r["coverage"]) for r in dK]); ratK = np.array([float(r["interval_score"]) / float(R[cell(r)]["interval_score"]) for r in dK])
    c1 = ((covK >= 0.87) & (covK <= 0.93)).mean() >= 2 / 3; c2 = np.median(ratK) <= 1.05
    L.append(f"  ONCEDEN SABITLENEN OLCUT (K): kapsama kosulu {'SAGLANDI' if c1 else 'SAGLANMADI'} ({int(((covK >= 0.87) & (covK <= 0.93)).sum())}/39, gereken 26); "
             f"aralik skoru kosulu {'SAGLANDI' if c2 else 'SAGLANMADI'} (medyan oran {np.median(ratK):.3f}, gereken <= 1.05)  ==>  {'BASARILI' if (c1 and c2) else 'BASARISIZ'}")
    L.append("")
    G = load("tablo_eksik_veri.csv")
    f = lambda r, k: float(r[k])  # noqa: E731
    L.append("DENEY 2: TAHMIN ANINDA EKSIK VERI, 117 hucre = 13 istasyon-donem x 3 ufuk x 3 bosluk uzunlugu (ANN)")
    L.append("  RMSE degisimi %, negatif = ilk yontem daha iyi. DM: HLN, p < 0.05, ilk yontem iyi / kotu.")

    def cmp(d, a, b, pk=None):
        v = np.array([100 * (f(r, a) / f(r, b) - 1) for r in d])
        s = f"medyan {np.median(v):+6.2f} [{np.percentile(v, 25):+6.2f}, {np.percentile(v, 75):+6.2f}]  dusuk {int((v < 0).sum()):3d}/{v.size}"
        if pk:
            s += f"  DM {sum(1 for r in d if f(r, 'p_' + pk) < 0.05 and f(r, 'DM_' + pk) < 0)}/{sum(1 for r in d if f(r, 'p_' + pk) < 0.05 and f(r, 'DM_' + pk) > 0)}"
        return s, v
    for lab, d in [("tum hucreler", G)] + [(f"bosluk {g} gun", [r for r in G if r["gap"] == g]) for g in ("1", "3", "7")] + [(f"h = {h}", [r for r in G if r["horizon"] == h]) for h in ("1", "3", "7")]:
        L.append(f"  [{lab}]")
        L.append(f"     AVKF (ilerletilmis) vs ham (son olcumle doldurma)   {cmp(d, 'RMSE_avkf_prop', 'RMSE_raw_locf', 'avkf_vs_locf')[0]}")
        L.append(f"     AVKF (ilerletilmis) vs ham (ayrica egitilmis)        {cmp(d, 'RMSE_avkf_prop', 'RMSE_raw_ded', 'avkf_vs_ded')[0]}")
        L.append(f"     AVKF-SS (h+g adim)  vs ham (son olcumle doldurma)   {cmp(d, 'RMSE_ss_gap', 'RMSE_raw_locf')[0]}")
        L.append(f"     ham (son olcumle)   vs ham (ayrica egitilmis)        {cmp(d, 'RMSE_raw_locf', 'RMSE_raw_ded')[0]}")
        L.append(f"     Eksiksiz veriye gore bozulma: ham son olcumle {np.median([100 * (f(r, 'RMSE_raw_locf') / f(r, 'RMSE_raw_complete') - 1) for r in d]):+6.1f} %, "
                 f"AVKF ilerletilmis {np.median([100 * (f(r, 'RMSE_avkf_prop') / f(r, 'RMSE_avkf_complete') - 1) for r in d]):+6.1f} %, "
                 f"ham ayrica egitilmis {np.median([100 * (f(r, 'RMSE_raw_ded') / f(r, 'RMSE_raw_complete') - 1) for r in d]):+6.1f} %, "
                 f"persistence {np.median([100 * (f(r, 'RMSE_pers_gap') / f(r, 'RMSE_raw_complete') - 1) for r in d]):+6.1f} %")
    _, v1 = cmp(G, "RMSE_avkf_prop", "RMSE_raw_locf"); _, v2 = cmp(G, "RMSE_avkf_prop", "RMSE_raw_ded")
    a, b, c = (v1 < 0).mean() >= 2 / 3, np.median(v1) <= -2.0, np.median(v2) <= 2.0
    L.append(f"  ONCEDEN SABITLENEN OLCUT: son olcumle doldurmadan dusuk hucre orani {'SAGLANDI' if a else 'SAGLANMADI'} ({int((v1 < 0).sum())}/117, gereken 78); "
             f"medyan fark {'SAGLANDI' if b else 'SAGLANMADI'} ({np.median(v1):+.2f} %, gereken <= -2); ayrica egitilmis hama gore {'SAGLANDI' if c else 'SAGLANMADI'} "
             f"({np.median(v2):+.2f} %, gereken <= +2)  ==>  {'BASARILI' if (a and b and c) else 'BASARISIZ'}")
    txt = "\n".join(L)
    (OUT / "ozet_yapisal.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
