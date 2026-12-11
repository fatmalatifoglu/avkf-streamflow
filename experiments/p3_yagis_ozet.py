# -*- coding: utf-8 -*-
"""Yagisli deneyin ozeti ve onceden sabitlenen olcutun degerlendirmesi (OKU_BENI_P7.txt)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_analiz_set as S  # noqa: E402

OUT = S.OUT / "yagis"
VAR = ("Raw", "Raw+P", "AVKF", "AVKF+P", "Raw+PT", "AVKF+PT")
PAIRS = [("AVKF+P", "Raw+P"), ("Raw+P", "Raw"), ("AVKF+P", "AVKF"), ("AVKF", "Raw"),
         ("AVKF+PT", "Raw+PT"), ("Raw+PT", "Raw+P"), ("AVKF+PT", "AVKF+P"), ("Raw+PT", "Raw"), ("AVKF+PT", "AVKF")]


def load():
    cases, metas = [], []
    for tag, Sd in S.SETS.items():
        for sid in Sd["sites"]:
            f = OUT / f"preds_{tag}_{sid}.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            metas.append(json.loads(str(z["meta"])))
            for h in S.HZ:
                for l in S.LRN:
                    if f"pred_h{h}_Raw-{l}" not in z.files:
                        continue
                    c = dict(set=tag, site=sid, h=h, lrn=l, obs=z[f"obs_h{h}"])
                    for v in VAR:
                        c[v] = z[f"pred_h{h}_{v}-{l}"]
                    cases.append(c)
    return cases, metas


def main():
    cases, metas = load()
    L = []
    L.append(f"YAGISLI DENEY: {len(cases)} vaka ({len(metas)} istasyon-donem x ufuk x ogrenici). Yagis: Daymet havza ortalamasi, {metas[0]['met_first']} .. {metas[0]['met_last']}.")
    L.append("Tum modeller yagis ozelliklerinin tanimli oldugu orijinlerle egitildi (1980-01-30 sonrasi); test Daymet'in son gununde biter.")
    for m in metas:
        L.append(f"   {m['tag']:7s} {S.NAMES[m['site']]:13s} egitim/dogrulama/test orijin (h=1): {m['n_train_val_test']['1']}  test {m['test_first']} .. {m['test_last']}")
    L.append("")
    L.append("RMSE DEGISIMI % = 100 * (RMSE_birinci / RMSE_ikinci - 1), negatif = birinci daha iyi. P = yagis, PT = yagis + sicaklik.")
    for lab, cs in [("Uc kume birlikte", cases)] + [(S.SETS[t]["label"], [c for c in cases if c["set"] == t]) for t in S.SETS]:
        if not cs:
            continue
        L.append(f"=== {lab}: {len(cs)} vaka ===")
        L.append(S.HDR)
        L += [S.line(a, b, S.compare(cs, a, b)) for a, b in PAIRS]
        L.append("")
    L.append("ISTASYON-DONEM BAZINDA medyan % (9 vaka): yagisin ham gecikmeye kazanci (Raw+P vs Raw) | h=1'de | AVKF+P vs Raw+P | AVKF+P dusuk vaka")
    for tag, Sd in S.SETS.items():
        for sid in Sd["sites"]:
            cs = [c for c in cases if c["set"] == tag and c["site"] == sid]
            if not cs:
                continue
            a = np.array([x[0] for x in S.compare(cs, "Raw+P", "Raw")]); a1 = np.array([x[0] for x in S.compare([c for c in cs if c["h"] == 1], "Raw+P", "Raw")])
            b = np.array([x[0] for x in S.compare(cs, "AVKF+P", "Raw+P")])
            L.append(f"   {tag:7s} {S.NAMES[sid]:13s} {np.median(a):+7.2f} | {np.median(a1):+7.2f} | {np.median(b):+6.2f} | {int((b < 0).sum())}/{b.size}")
    # ---- onceden sabitlenen olcut
    d = S.compare(cases, "AVKF+P", "Raw+P")
    pc = np.array([x[0] for x in d]); p = np.array([x[2] for x in d]); st = np.array([x[1] for x in d])
    qv = S.bh(p)
    win, los = int(((qv < 0.05) & (st < 0)).sum()), int(((qv < 0.05) & (st > 0)).sum())
    c1, c2, c3 = (pc < 0).mean() >= 2 / 3, np.median(pc) <= -1.0, (win >= 2 * los and win > 0)
    L.append("")
    L.append(f"ONCEDEN SABITLENEN OLCUT (AVKF+P, Raw+P'ye gore): dusuk vaka orani {'SAGLANDI' if c1 else 'SAGLANMADI'} ({int((pc < 0).sum())}/{pc.size}, gereken {int(np.ceil(2 * pc.size / 3))}); "
             f"medyan {'SAGLANDI' if c2 else 'SAGLANMADI'} ({np.median(pc):+.2f} %, gereken <= -1); BH anlamli iyi/kotu {'SAGLANDI' if c3 else 'SAGLANMADI'} ({win}/{los}, gereken iyi >= 2 x kotu)"
             f"  ==>  {'BASARILI' if (c1 and c2 and c3) else 'BASARISIZ'}")
    txt = "\n".join(x for x in L if x is not None)
    (OUT / "ozet_yagis.txt").write_text(txt, encoding="utf-8")
    with open(OUT / "tablo_yagis_vaka_rmse.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "site", "station", "horizon", "learner", "n_test"] + list(VAR))
        for c in cases:
            w.writerow([c["set"], c["site"], S.NAMES[c["site"]], c["h"], c["lrn"], c["obs"].size] + [round(S.rm(c, v), 4) for v in VAR])
    print(txt)


if __name__ == "__main__":
    main()
