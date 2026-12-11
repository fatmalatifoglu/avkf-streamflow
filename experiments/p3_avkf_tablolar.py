# -*- coding: utf-8 -*-
"""AVKF sonuclarini v2 tablo bicimine getirir (sekil betikleri ve makale tablolari icin). Her kume icin:
  avkf_tablo/<kume>/tablo_metrik.csv     tablo_5istasyon_metrik.csv ile ayni sutunlar; kayitli tum modeller + AVKF-<L> (SS girdili, gonderilen yontem),
                                         AVKF-noSS-<L>, AVKF-SS (yalniz durum-uzayi). Varsa AVKF-c-<L>, AVKF-VT-<L> de eklenir.
  avkf_tablo/<kume>/tablo_dm.csv         tablo_dm_coklu.csv bicimi: AVKF-<L> x {Raw, HarmReg, EMD, VMD, VKF, AVKF-SS}; BH/Holm kume ici tek aile ve istasyon ici.
  avkf_tablo/<kume>/tahmin_<id>.npz      AVKF test tahminleri (debi uzayi) + obs
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_avkf_vs_cavkf as P  # noqa: E402
import p3_analiz_set as S  # noqa: E402
import p3_testler_avkf as T  # noqa: E402

A, C = P.A, P.C
OUT = P.OUT
TAB = OUT / "avkf_tablo"
REFS = ("Raw", "HarmReg", "EMD", "VMD", "VKF", "AVKF-SS")


def station_info(tag, sid):
    Sd = S.SETS[tag]
    f = Sd["res"](sid) / "tablo_5istasyon_metrik.csv"
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["site"] == sid:
                return r["station"], r["regime"]
    return S.NAMES[sid], ""


def build(tag):
    Sd = S.SETS[tag]
    out = TAB / tag
    out.mkdir(parents=True, exist_ok=True)
    mrows, drows, drows_c = [], [], []
    for sid in Sd["sites"]:
        pf = Sd["pred"](sid)
        if not pf.exists():
            continue
        z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
        zp = np.load(pf, allow_pickle=True)
        ss = T.avkf_ss(tag, sid)
        cf = (OUT / f"preds_clean_{sid}.npz") if tag == "ana" else (OUT / tag / f"preds_clean_{sid}.npz")
        zc = np.load(cf, allow_pickle=True) if cf.exists() else None
        vf = OUT / "vt" / tag / f"preds_{sid}.npz"
        zv = np.load(vf, allow_pickle=True) if vf.exists() else None
        sname, regime = station_info(tag, sid)
        store = {}
        for h in S.HZ:
            obs = z[f"obs_h{h}"]
            thr = float(np.quantile(obs, 0.95))
            preds = {k[len(f"pred_h{h}_"):]: z[k] for k in z.files if k.startswith(f"pred_h{h}_")}
            for l in S.LRN:
                preds[f"AVKF-{l}"] = zp[f"pred_h{h}_AVKF+SS-{l}"]
                preds[f"AVKF-noSS-{l}"] = zp[f"pred_h{h}_AVKF-{l}"]
                if zc is not None:
                    preds[f"AVKF-c-{l}"] = zc[f"pred_h{h}_AVKF+SS-c-{l}"]
                    preds[f"AVKF-noSS-c-{l}"] = zc[f"pred_h{h}_AVKF-c-{l}"]
                if zv is not None:
                    preds[f"AVKF-VT-{l}"] = zv[f"pred_h{h}_AVKF-VT+SS-{l}"]
                    preds[f"AVKF-VT-noSS-{l}"] = zv[f"pred_h{h}_AVKF-VT-{l}"]
            preds["AVKF-SS"] = ss[h]
            store[f"obs_h{h}"] = obs
            for nm, pr in preds.items():
                if nm.startswith("AVKF") or nm in ("Persistence", "ANN", "SVR", "GPR"):
                    store[f"pred_h{h}_{nm}"] = pr
                met = C.full_metrics(obs, pr, thr)
                mrows.append(dict(site=sid, station=sname, regime=regime, horizon=h, model=nm, **met))
            for l in S.LRN:
                for mdl, dst in (("AVKF", drows), ("AVKF-c", drows_c)):
                    if f"{mdl}-{l}" not in preds:
                        continue
                    pa = preds[f"{mdl}-{l}"]
                    for ref in REFS:
                        key = l if ref == "Raw" else ("AVKF-SS" if ref == "AVKF-SS" else f"{ref}-{l}")
                        dm, p = A.diebold_mariano(pa - obs, preds[key] - obs, h)
                        dst.append(dict(site=sid, station=sname, regime=regime, horizon=h, learner=l, model=f"{mdl}-{l}", reference=key,
                                        RMSE_model=float(np.sqrt(np.mean((pa - obs) ** 2))), RMSE_ref=float(np.sqrt(np.mean((preds[key] - obs) ** 2))),
                                        DM=dm, p_raw=p))
        np.savez_compressed(out / f"tahmin_{sid}.npz", **store)
    if not drows:
        return
    for dr in (drows, drows_c):
        if not dr:
            continue
        p = np.array([r["p_raw"] for r in dr])
        for r, a, b in zip(dr, C.bh_fdr(p), C.holm_bonferroni(p)):
            r["q_BH_global"], r["p_Holm_global"] = float(a), float(b)
        for sid in {r["site"] for r in dr}:
            idx = [i for i, r in enumerate(dr) if r["site"] == sid]
            ps = p[idx]
            for i, a, b in zip(idx, C.bh_fdr(ps), C.holm_bonferroni(ps)):
                dr[i]["q_BH_station"], dr[i]["p_Holm_station"] = float(a), float(b)
    for name, rows in (("tablo_metrik.csv", mrows), ("tablo_dm.csv", drows), ("tablo_dm_c.csv", drows_c)):
        if not rows:
            continue
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    # kayitli tabloyla tutarlilik (Raw-ANN ve EMD-SVR RMSE)
    chk = 0.0
    for sid in Sd["sites"]:
        f = Sd["res"](sid) / "tablo_5istasyon_metrik.csv"
        if not f.exists():
            continue
        ref = {(r["site"], int(r["horizon"]), r["model"]): float(r["RMSE"]) for r in csv.DictReader(open(f, newline="", encoding="utf-8"))}
        for r in mrows:
            k = (r["site"], r["horizon"], r["model"])
            if r["site"] == sid and k in ref:
                chk = max(chk, abs(r["RMSE"] - ref[k]) / ref[k])
    print(f"{tag}: {len(mrows)} metrik satiri, {len(drows)} DM satiri; kayitli tablolarla en buyuk goreli RMSE farki {chk:.1e}", flush=True)


if __name__ == "__main__":
    for tag in S.SETS:
        build(tag)
