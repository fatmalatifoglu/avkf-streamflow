# -*- coding: utf-8 -*-
"""AVKF (gonderilen) ile C-AVKF karsilastirmasinin ozeti: vaka tablosu, medyan RMSE degisimi, HLN-DM ve BH."""
import csv
import sys
from pathlib import Path

import numpy as np

SP = Path(__import__("os").environ.get("AVKF_HOME") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(SP / "core/akim_gunluk"))
import akim_tahmin as A  # noqa: E402

RES = SP / "stage1/ana"
OUT = SP / "results"
SITES = ["01554000", "06191500", "13317000", "06934500", "02177000"]
NAMES = {"01554000": "Susquehanna", "06191500": "Yellowstone", "13317000": "Salmon", "06934500": "Missouri", "02177000": "Chattooga"}
HZ = (1, 3, 7)
LRN = ("ANN", "SVR", "GPR")
AV = ("AVKF+SS", "AVKF", "AVKF-Sel")


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    q = np.empty(n)
    ranked = p[o] * n / (np.arange(n) + 1)
    q[o] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1.0)


def get(z, zp, h, model, lrn):
    if model in AV:
        return zp[f"pred_h{h}_{model}-{lrn}"]
    if model == "Raw":
        return z[f"pred_h{h}_{lrn}"]
    return z[f"pred_h{h}_{model}-{lrn}"]


def main():
    cases = []
    for sid in SITES:
        pf = OUT / f"preds_{sid}.npz"
        if not pf.exists():
            continue
        z = np.load(RES / f"istasyon_{sid}.npz", allow_pickle=True)
        zp = np.load(pf, allow_pickle=True)
        for h in HZ:
            obs = z[f"obs_h{h}"]
            for l in LRN:
                if f"pred_h{h}_AVKF-{l}" not in zp.files:
                    continue
                c = dict(site=sid, h=h, lrn=l, obs=obs)
                for m in ("Raw", "HarmReg", "EMD", "VMD", "VKF", "RAVKF-20lag", "C-AVKF") + AV:
                    c[m] = get(z, zp, h, m, l)
                cases.append(c)
    n = len(cases)
    print(f"vaka sayisi: {n} (istasyon x ufuk x ogrenici)\n")

    def rm(c, m):
        return float(np.sqrt(np.mean((c[m] - c["obs"]) ** 2)))

    # ---- vaka tablosu
    with open(OUT / "tablo_vaka_rmse.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["site", "station", "h", "learner", "Raw", "HarmReg", "EMD", "VMD", "VKF", "RAVKF-20lag", "C-AVKF", "AVKF+SS", "AVKF", "AVKF-Sel"])
        for c in cases:
            w.writerow([c["site"], NAMES[c["site"]], c["h"], c["lrn"]] + [round(rm(c, m), 4) for m in
                       ("Raw", "HarmReg", "EMD", "VMD", "VKF", "RAVKF-20lag", "C-AVKF", "AVKF+SS", "AVKF", "AVKF-Sel")])

    pairs = [("C-AVKF", "AVKF+SS"), ("C-AVKF", "AVKF"), ("C-AVKF", "AVKF-Sel"),
             ("AVKF", "AVKF+SS"), ("AVKF-Sel", "AVKF"),
             ("AVKF+SS", "Raw"), ("AVKF", "Raw"), ("AVKF-Sel", "Raw"), ("C-AVKF", "Raw"),
             ("AVKF+SS", "HarmReg"), ("C-AVKF", "HarmReg"),
             ("AVKF+SS", "EMD"), ("C-AVKF", "EMD"), ("AVKF+SS", "VMD"), ("C-AVKF", "VMD"),
             ("AVKF+SS", "VKF"), ("C-AVKF", "VKF")]
    rows = []
    for (a, b) in pairs:
        d = []
        for c in cases:
            ra, rb = rm(c, a), rm(c, b)
            st, p = A.diebold_mariano(c[a] - c["obs"], c[b] - c["obs"], c["h"])
            d.append((100.0 * (ra / rb - 1.0), st, p, c["lrn"], c["h"], c["site"]))
        rows.append((a, b, d))

    out = []
    out.append("RMSE DEGISIMI (%) = 100 * (RMSE_birinci / RMSE_ikinci - 1). Negatif: birinci model daha iyi.")
    out.append("n_dusuk = birinci modelin RMSE'sinin daha dusuk oldugu vaka sayisi. DM: HLN-DM, p<0.05 (ham) ve BH q<0.05 (her karsilastirma icinde, aile boyu = vaka sayisi).")
    out.append("")
    hdr = f"{'birinci':10s} {'ikinci':9s} | {'tum vaka medyan [Q1,Q3]':30s} {'n_dusuk':8s} {'DM ham':9s} {'BH':7s} | ANN med   SVR med   GPR med"
    out.append(hdr)
    for a, b, d in rows:
        pc = np.array([x[0] for x in d])
        p = np.array([x[2] for x in d])
        st = np.array([x[1] for x in d])
        q = bh(p)
        lo = int((pc < 0).sum())
        better_raw = int(((p < 0.05) & (st < 0)).sum()); worse_raw = int(((p < 0.05) & (st > 0)).sum())
        better_bh = int(((q < 0.05) & (st < 0)).sum()); worse_bh = int(((q < 0.05) & (st > 0)).sum())
        q1, md, q3 = np.percentile(pc, [25, 50, 75])
        per = []
        for l in LRN:
            sel = np.array([x[3] == l for x in d])
            per.append(f"{np.median(pc[sel]):+6.2f}" if sel.any() else "   n/a")
        out.append(f"{a:10s} {b:9s} | {md:+6.2f} [{q1:+6.2f},{q3:+6.2f}]{'':9s} {lo:3d}/{n:<4d} {better_raw}/{worse_raw}{'':5s} {better_bh}/{worse_bh}{'':3s} | " + "   ".join(per))
    out.append("")
    out.append("(DM ham ve BH sutunlari: birinci model daha iyi / daha kotu anlamli vaka sayisi)")

    # ---- ufka gore C-AVKF vs AVKF+SS ve AVKF
    out.append("")
    out.append("UFUK VE OGRENICIYE GORE MEDYAN RMSE DEGISIMI (%), C-AVKF'nin AVKF+SS ve AVKF'ye gore")
    for ref in ("AVKF+SS", "AVKF", "AVKF-Sel"):
        d = [x for a, b, dd in rows if a == "C-AVKF" and b == ref for x in dd]
        line = f"  C-AVKF vs {ref:9s}"
        for h in HZ:
            v = [x[0] for x in d if x[4] == h]
            line += f"  h={h}: {np.median(v):+6.2f}"
        out.append(line)
    out.append("")
    out.append("ISTASYON BAZINDA MEDYAN RMSE DEGISIMI (%), (C-AVKF vs AVKF+SS) | (C-AVKF vs AVKF) | (AVKF+SS vs Raw) | (C-AVKF vs Raw)")
    keyed = {(a, b): dd for a, b, dd in rows}
    for sid in SITES:
        def med(a, b):
            v = [x[0] for x in keyed[(a, b)] if x[5] == sid]
            return f"{np.median(v):+6.2f}" if v else "   n/a"
        out.append(f"  {NAMES[sid]:12s} {med('C-AVKF', 'AVKF+SS')} | {med('C-AVKF', 'AVKF')} | {med('AVKF+SS', 'Raw')} | {med('C-AVKF', 'Raw')}")

    # ---- Sunbury ANN, makale Tablo 1 ile
    out.append("")
    out.append("SUNBURY ANN, makale Tablo 1 ile tutarlilik (makalede: Raw-ANN 221.6 / 546.6 / 672.9, AVKF-ANN 218.7 / 550.4 / 679.3):")
    for c in cases:
        if c["site"] == "01554000" and c["lrn"] == "ANN":
            out.append(f"  h={c['h']}: Raw {rm(c, 'Raw'):7.2f}  AVKF+SS {rm(c, 'AVKF+SS'):7.2f}  AVKF {rm(c, 'AVKF'):7.2f}  AVKF-Sel {rm(c, 'AVKF-Sel'):7.2f}  C-AVKF {rm(c, 'C-AVKF'):7.2f}")
    txt = "\n".join(out)
    (OUT / "ozet_avkf_vs_cavkf.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
