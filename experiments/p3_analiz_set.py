# -*- coding: utf-8 -*-
"""AVKF (gonderilen) sonuclarinin uc degerlendirme kumesinde ozeti: ana (2016-2026, 5 istasyon), kaydir (2006-2016, ayni 5 istasyon),
yeni (2016-2026, 3 yeni havza). Karsilastirma: Raw, HarmReg, EMD, VMD, VKF, C-AVKF, Persistence. HLN-DM ve BH (kume ici, karsilastirma basina)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

SP = Path(__import__("os").environ.get("AVKF_HOME") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(SP / "core/akim_gunluk"))
import akim_tahmin as A  # noqa: E402

OUT = SP / "results"
KAY = SP / "stage1/kaydir"
YEN = SP / "stage1/yeni"
MAIN5 = ["01554000", "06191500", "13317000", "06934500", "02177000"]
NEW3 = ["01646500", "03451500", "12134500"]
NAMES = {"01554000": "Susquehanna", "06191500": "Yellowstone", "13317000": "Salmon", "06934500": "Missouri", "02177000": "Chattooga",
         "01646500": "Potomac", "03451500": "French Broad", "12134500": "Skykomish"}
SETS = {
    "ana": dict(label="Ana kume (test 2016-2026, 5 istasyon)", sites=MAIN5, res=lambda s: SP / "stage1/ana", pred=lambda s: OUT / f"preds_{s}.npz"),
    "kaydir": dict(label="Kaydirilmis donem (test 2006-2016, ayni 5 istasyon)", sites=MAIN5, res=lambda s: KAY, pred=lambda s: OUT / "kaydir" / f"preds_{s}.npz"),
    "yeni": dict(label="Yeni havzalar (test 2016-2026, 3 istasyon)", sites=NEW3, res=lambda s: YEN / f"yeni_{s}", pred=lambda s: OUT / "yeni" / f"preds_{s}.npz"),
}
HZ = (1, 3, 7)
LRN = ("ANN", "SVR", "GPR")
STORED = ("Raw", "HarmReg", "EMD", "VMD", "VKF", "RAVKF-20lag", "C-AVKF")
MINE = ("AVKF+SS", "AVKF")
VTV = ("AVKF-VT+SS", "AVKF-VT")


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    q = np.empty(n)
    ranked = p[o] * n / (np.arange(n) + 1)
    q[o] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1.0)


def load_cases(tag, with_vt=True):
    S = SETS[tag]
    cases = []
    for sid in S["sites"]:
        pf = S["pred"](sid)
        if not pf.exists():
            continue
        z = np.load(S["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
        zp = np.load(pf, allow_pickle=True)
        vf = OUT / "vt" / tag / f"preds_{sid}.npz"
        zv = np.load(vf, allow_pickle=True) if (with_vt and vf.exists()) else None
        cf = (OUT / f"preds_clean_{sid}.npz") if tag == "ana" else (OUT / tag / f"preds_clean_{sid}.npz")
        zc = np.load(cf, allow_pickle=True) if cf.exists() else None
        for h in HZ:
            obs = z[f"obs_h{h}"]
            for l in LRN:
                c = dict(set=tag, site=sid, h=h, lrn=l, obs=obs, Persistence=z[f"pred_h{h}_Persistence"])
                c["Raw"] = z[f"pred_h{h}_{l}"]
                for m in STORED[1:]:
                    c[m] = z[f"pred_h{h}_{m}-{l}"]
                for m in MINE:
                    c[m] = zp[f"pred_h{h}_{m}-{l}"]
                if zv is not None:
                    for m in VTV:
                        c[m] = zv[f"pred_h{h}_{m}-{l}"]
                if zc is not None:
                    for m in ("AVKF+SS-c", "AVKF-c"):
                        c[m] = zc[f"pred_h{h}_{m}-{l}"]
                cases.append(c)
    return cases


def rm(c, m):
    return float(np.sqrt(np.mean((c[m] - c["obs"]) ** 2)))


def compare(cases, a, b):
    d = []
    for c in cases:
        if a not in c or b not in c:
            continue
        st, p = A.diebold_mariano(c[a] - c["obs"], c[b] - c["obs"], c["h"])
        d.append((100.0 * (rm(c, a) / rm(c, b) - 1.0), st, p, c["lrn"], c["h"], c["site"], c["set"]))
    return d


def line(a, b, d, per="lrn"):
    if not d:
        return None
    pc = np.array([x[0] for x in d]); p = np.array([x[2] for x in d]); st = np.array([x[1] for x in d])
    q = bh(p)
    n = pc.size
    q1, md, q3 = np.percentile(pc, [25, 50, 75])
    s = (f"{a:11s} {b:11s} | {md:+6.2f} [{q1:+6.2f},{q3:+6.2f}]  {int((pc < 0).sum()):2d}/{n:<3d} "
         f"{int(((p < .05) & (st < 0)).sum()):2d}/{int(((p < .05) & (st > 0)).sum()):<2d}  {int(((q < .05) & (st < 0)).sum()):2d}/{int(((q < .05) & (st > 0)).sum()):<2d} "
         f"| >+5%: {int((pc > 5).sum()):2d}  <-5%: {int((pc < -5).sum()):2d} |")
    for l in LRN:
        v = pc[np.array([x[3] == l for x in d])]
        s += f" {np.median(v):+6.2f}"
    s += " |"
    for h in HZ:
        v = pc[np.array([x[4] == h for x in d])]
        s += f" {np.median(v):+6.2f}"
    return s


HDR = (f"{'birinci':11s} {'ikinci':11s} | {'medyan [Q1,Q3] %':24s} {'n_dusuk':6s} {'DM ham':6s} {'BH':6s}| {'kuyruk':22s}| ANN    SVR    GPR   | h=1    h=3    h=7")
PAIRS = [("AVKF+SS", "Raw"), ("AVKF", "Raw"), ("C-AVKF", "Raw"), ("AVKF-VT+SS", "Raw"), ("AVKF-VT", "Raw"),
         ("AVKF+SS", "Persistence"),
         ("AVKF+SS", "HarmReg"), ("AVKF", "HarmReg"),
         ("AVKF+SS", "EMD"), ("AVKF", "EMD"), ("C-AVKF", "EMD"), ("AVKF-VT+SS", "EMD"),
         ("AVKF+SS", "VMD"), ("AVKF", "VMD"), ("C-AVKF", "VMD"), ("AVKF-VT+SS", "VMD"),
         ("AVKF+SS", "VKF"), ("AVKF", "VKF"), ("C-AVKF", "VKF"), ("AVKF-VT+SS", "VKF"),
         ("AVKF+SS", "C-AVKF"), ("AVKF", "C-AVKF"), ("AVKF", "AVKF+SS"),
         ("AVKF-VT+SS", "AVKF+SS"), ("AVKF-VT", "AVKF"), ("AVKF-VT+SS", "C-AVKF"),
         ("AVKF+SS-c", "Raw"), ("AVKF-c", "Raw"), ("AVKF+SS-c", "AVKF+SS"), ("AVKF+SS-c", "HarmReg"), ("AVKF+SS-c", "EMD"), ("AVKF+SS-c", "VMD"),
         ("AVKF+SS-c", "VKF"), ("AVKF+SS-c", "C-AVKF"),
         ("Raw", "EMD"), ("Raw", "VMD"), ("Raw", "VKF"), ("Raw", "HarmReg")]


def main():
    allc = []
    out = ["RMSE DEGISIMI (%) = 100 * (RMSE_birinci / RMSE_ikinci - 1). Negatif: birinci model daha iyi.",
           "n_dusuk: birincinin RMSE'si dusuk olan vaka sayisi. DM ham: HLN-DM p<0.05, birinci iyi/kotu. BH: ayni, BH q<0.05 (karsilastirma ici aile).",
           "kuyruk: birincinin ikinciden %5'ten fazla kotu (>+5%) ve %5'ten fazla iyi (<-5%) oldugu vaka sayisi.", ""]
    for tag, S in SETS.items():
        cases = load_cases(tag)
        if not cases:
            continue
        allc += cases
        out.append(f"=== {S['label']}: {len(cases)} vaka ===")
        out.append(HDR)
        for a, b in PAIRS:
            s = line(a, b, compare(cases, a, b))
            if s:
                out.append(s)
        out.append("")
        with open(OUT / f"tablo_vaka_rmse_{tag}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            cols = ["Persistence"] + list(STORED) + list(MINE) + [m for m in VTV + ("AVKF+SS-c", "AVKF-c") if all(m in c for c in cases)]
            w.writerow(["set", "site", "station", "h", "learner"] + cols)
            for c in cases:
                w.writerow([tag, c["site"], NAMES[c["site"]], c["h"], c["lrn"]] + [round(rm(c, m), 4) for m in cols])
    out.append(f"=== Uc kume birlikte: {len(allc)} vaka ===")
    out.append(HDR)
    for a, b in PAIRS:
        s = line(a, b, compare(allc, a, b))
        if s:
            out.append(s)
    conf = [c for c in allc if c["set"] != "ana"]
    out.append("")
    out.append(f"=== Onay kumeleri (kaydir + yeni): {len(conf)} vaka ===")
    out.append(HDR)
    for a, b in PAIRS:
        s = line(a, b, compare(conf, a, b))
        if s:
            out.append(s)
    # istasyon bazinda
    out.append("")
    out.append("ISTASYON BAZINDA medyan RMSE degisimi (%): AVKF+SS vs Raw | vs EMD | vs VMD | vs VKF | vs C-AVKF")
    for tag, S in SETS.items():
        cs = [c for c in allc if c["set"] == tag]
        for sid in S["sites"]:
            cc = [c for c in cs if c["site"] == sid]
            if not cc:
                continue
            v = [np.median([x[0] for x in compare(cc, "AVKF+SS", b)]) for b in ("Raw", "EMD", "VMD", "VKF", "C-AVKF")]
            out.append(f"  {tag:7s} {NAMES[sid]:13s} " + " | ".join(f"{x:+6.2f}" for x in v))
    txt = "\n".join(out)
    (OUT / "ozet_avkf_uc_kume.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
