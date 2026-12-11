# -*- coding: utf-8 -*-
"""
AVKF (gonderilen yontem, AVKF+SS girdili) icin anlamlilik testleri ve olay metrikleri; uc degerlendirme kumesinde.

Testler (p2_common.dm_pair ile ayni tanimlar): HLN-DM (debi uzayi), 45 gunluk blok bootstrap SE'li z testi (debi ve log uzayi),
BH ve Holm (kume icinde tek aile). Aile: AVKF-<ogrenici> x {Raw, HarmReg, EMD, VMD, VKF (ayni ogrenici), AVKF-SS} x 3 ufuk x istasyon.
Ana kumede 5 x 3 x 3 x 6 = 270 test.
Olay metrikleri: Q95 esigi (test donemi gozlemleri), POD / CSI Wilson %95, FAR, tepe yanliligi, 45 gunluk blok bootstrap POD araligi.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_avkf_vs_cavkf as P  # noqa: E402
import p3_analiz_set as S  # noqa: E402
from avkf import VKFState  # noqa: E402

A, C = P.A, P.C
OUT = P.OUT
BLOCK, B_BOOT = 45, 4000
REFS = ("Raw", "HarmReg", "EMD", "VMD", "VKF", "AVKF-SS")
MAINM = "AVKF+SS"
SUF = ""


def block_se(d, L=BLOCK, B=3000, seed=0):
    rng = np.random.default_rng(seed)
    n = d.size
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, (B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :n]
    return float(d[idx].mean(1).std(ddof=1))


def dm_pair(pred_a, pred_b, obs, h, seed=0):
    dm, p = A.diebold_mariano(pred_a - obs, pred_b - obs, h)
    dq = (pred_a - obs) ** 2 - (pred_b - obs) ** 2
    dl = (np.log(pred_a) - np.log(obs)) ** 2 - (np.log(pred_b) - np.log(obs)) ** 2
    zq = dq.mean() / block_se(dq, seed=seed)
    zl = dl.mean() / block_se(dl, seed=seed)
    return dict(DM_HLN=dm, p_HLN=p, z_block_q=float(zq), p_block_q=float(2 * norm.sf(abs(zq))),
                z_block_log=float(zl), p_block_log=float(2 * norm.sf(abs(zl))),
                RMSE_A=float(np.sqrt(np.mean((pred_a - obs) ** 2))), RMSE_B=float(np.sqrt(np.mean((pred_b - obs) ** 2))))


def n_events(flag, gap=7):
    idx = np.flatnonzero(flag)
    return 0 if idx.size == 0 else 1 + int(np.sum(np.diff(idx) >= gap))


def pod_block_ci(obs, pred, thr, seed=0):
    rng = np.random.default_rng(seed)
    ohi, phi = obs >= thr, pred >= thr
    nb = obs.size // BLOCK
    o, p = ohi[: nb * BLOCK].reshape(nb, BLOCK), phi[: nb * BLOCK].reshape(nb, BLOCK)
    bh_, bm = (o & p).sum(1), (o & ~p).sum(1)
    idx = rng.integers(0, nb, (B_BOOT, nb))
    H, M = bh_[idx].sum(1), bm[idx].sum(1)
    podb = H / np.maximum(H + M, 1)
    return float(np.percentile(podb, 2.5)), float(np.percentile(podb, 97.5)), n_events(ohi)


def avkf_ss(tag, sid):
    """AVKF-SS (yalniz durum-uzayi) test tahminleri, debi uzayi: {h: dizi}."""
    Sd = S.SETS[tag]
    z = np.load(Sd["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    y = np.log(np.asarray(z["q"], float))
    ts = int(z["test_start"])
    origins = np.asarray(z["origins"]).astype(int)
    cache = OUT / ("" if tag == "ana" else tag) / f"avkf_ss_{sid}.npz"
    if cache.exists():
        zc = np.load(cache)
        return {h: zc[f"h{h}"] for h in S.HZ}
    if tag == "ana":
        zr = np.load(OUT / f"avkf_run_{sid}.npz")
        fcs = {h: zr[f"fc{h}"] for h in S.HZ}
    else:
        p = json.loads((OUT / tag / f"avkf_params_{sid}.json").read_text())
        m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
        fcs = m.filter(y, horizons=A.HORIZONS)["forecasts"]
    out = {}
    for h in S.HZ:
        te = (origins + h) >= ts
        out[h] = np.exp(fcs[h][origins][te])
    np.savez_compressed(cache, **{f"h{h}": out[h] for h in S.HZ})
    return out


def run_set(tag):
    cases = S.load_cases(tag, with_vt=False)
    if not cases:
        return [], []
    ss = {sid: avkf_ss(tag, sid) for sid in sorted({c["site"] for c in cases})}
    rows, met = [], []
    for c in cases:
        c["AVKF-SS"] = ss[c["site"]][c["h"]]
        assert c["AVKF-SS"].size == c["obs"].size
        for ref in REFS:
            rows.append(dict(set=tag, site=c["site"], station=S.NAMES[c["site"]], horizon=c["h"], learner=c["lrn"], model="AVKF", reference=ref,
                             **dm_pair(c[MAINM], c[ref], c["obs"], c["h"])))
    for k in ("p_HLN", "p_block_q", "p_block_log"):
        p = np.array([r[k] for r in rows])
        for nm, fn in (("BH", C.bh_fdr), ("Holm", C.holm_bonferroni)):
            for r, a in zip(rows, fn(p)):
                r[f"{k}_{nm}"] = float(a)
    # ---- metrikler ve olay istatistikleri
    seen = set()
    for c in cases:
        obs = c["obs"]
        thr = float(np.quantile(obs, 0.95))
        models = {"Persistence": c["Persistence"], "AVKF-SS": c["AVKF-SS"]} if (c["site"], c["h"]) not in seen else {}
        seen.add((c["site"], c["h"]))
        for m in ("Raw", "HarmReg", "EMD", "VMD", "VKF", "C-AVKF", "AVKF+SS", "AVKF", "AVKF+SS-c"):
            if m not in c:
                continue
            nm = {"Raw": c["lrn"], "AVKF+SS": f"AVKF-{c['lrn']}", "AVKF": f"AVKF(SS'siz)-{c['lrn']}", "AVKF+SS-c": f"AVKF-c-{c['lrn']}"}.get(m, f"{m}-{c['lrn']}")
            models[nm] = c[m]
        for nm, pr in models.items():
            fm = C.full_metrics(obs, pr, thr)
            lo, hi, nev = pod_block_ci(obs, pr, thr)
            met.append(dict(set=tag, site=c["site"], station=S.NAMES[c["site"]], horizon=c["h"], model=nm,
                            RMSE=fm["RMSE"], MAE=fm["MAE"], NSE=fm["NSE"], KGE=fm["KGE"], RMSE_peak=fm["RMSE_peak"], Bias_peak_pct=fm["Bias_peak_pct"],
                            POD=fm["POD"], POD_lo95=fm["POD_lo95"], POD_hi95=fm["POD_hi95"], POD_blok_lo=lo, POD_blok_hi=hi,
                            CSI=fm["CSI"], CSI_lo95=fm["CSI_lo95"], CSI_hi95=fm["CSI_hi95"], FAR=fm["FAR"],
                            n_flood_days=fm["n_flood_days"], n_independent_events=nev))
    return rows, met


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def summarize(tag, rows, L):
    L.append(f"=== {S.SETS[tag]['label']}: aile boyu {len(rows)} test ===")
    L.append(f"Model: {MAINM}. Kazanc/kayip = model daha iyi/kotu (RMSE yonu), p < 0.05. Sutunlar: ham | BH | Holm")
    for pk, lab in (("p_HLN", "HLN-DM (debi uzayi)"), ("p_block_q", "blok bootstrap, debi uzayi"), ("p_block_log", "blok bootstrap, log uzayi")):
        L.append(f"  {lab}:")
        for ref in REFS:
            d = [r for r in rows if r["reference"] == ref]

            def cnt(key, d=d):
                w = sum(1 for r in d if r[key] < 0.05 and r["RMSE_A"] < r["RMSE_B"])
                l_ = sum(1 for r in d if r[key] < 0.05 and r["RMSE_A"] > r["RMSE_B"])
                return f"{w:2d}/{l_:<2d}"
            pc = np.array([100 * (r["RMSE_A"] / r["RMSE_B"] - 1) for r in d])
            L.append(f"    vs {ref:8s} n={len(d):3d}  ham {cnt(pk)}  BH {cnt(pk + '_BH')}  Holm {cnt(pk + '_Holm')}   medyan dRMSE {np.median(pc):+6.2f} %  ({int((pc < 0).sum())}/{len(d)} dusuk)")
    L.append("")


def summarize_events(tag, met, L):
    L.append(f"--- Olay metrikleri (Q95), {S.SETS[tag]['label']} ---")
    L.append("  Medyanlar istasyon x ufuk x ogrenici uzerinden. POD farki = model POD - Raw POD (ayni ogrenici), yuzde puan.")
    by = {(m["site"], m["horizon"], m["model"]): m for m in met}
    sites = sorted({m["site"] for m in met})
    fam = [("Raw", lambda l: l), ("HarmReg", lambda l: f"HarmReg-{l}"), ("EMD", lambda l: f"EMD-{l}"), ("VMD", lambda l: f"VMD-{l}"), ("VKF", lambda l: f"VKF-{l}"),
           ("C-AVKF", lambda l: f"C-AVKF-{l}"), ("AVKF", lambda l: f"AVKF-{l}"), ("AVKF(SS'siz)", lambda l: f"AVKF(SS'siz)-{l}"), ("AVKF-c", lambda l: f"AVKF-c-{l}")]
    fam = [x for x in fam if (sites[0], 1, x[1]("ANN")) in by]
    L.append(f"  {'aile':13s} {'POD':>6s} {'CSI':>6s} {'FAR':>6s} {'tepe yanl. %':>12s} {'tepe RMSE/Raw':>14s} | POD farki medyan, [min, max], Wilson araligi Raw POD'unu dislayan vaka")
    for nm, key in fam:
        pod, csi, far, bias, prat, dpod, excl = [], [], [], [], [], [], 0
        for s in sites:
            for h in S.HZ:
                for l in S.LRN:
                    m = by[(s, h, key(l))]; r = by[(s, h, l)]
                    pod.append(m["POD"]); csi.append(m["CSI"]); far.append(m["FAR"]); bias.append(m["Bias_peak_pct"]); prat.append(100 * (m["RMSE_peak"] / r["RMSE_peak"] - 1))
                    dpod.append(100 * (m["POD"] - r["POD"]))
                    excl += int(r["POD"] < m["POD_lo95"] or r["POD"] > m["POD_hi95"])
        L.append(f"  {nm:13s} {np.median(pod):6.3f} {np.median(csi):6.3f} {np.median(far):6.3f} {np.median(bias):12.1f} {np.median(prat):+13.2f}% | {np.median(dpod):+5.1f}  [{min(dpod):+5.1f}, {max(dpod):+5.1f}]  {excl}/{len(dpod)}")
    for nm in ("Persistence", "AVKF-SS"):
        v = [by[(s, h, nm)] for s in sites for h in S.HZ]
        L.append(f"  {nm:13s} {np.median([m['POD'] for m in v]):6.3f} {np.median([m['CSI'] for m in v]):6.3f} {np.median([m['FAR'] for m in v]):6.3f} {np.median([m['Bias_peak_pct'] for m in v]):12.1f}")
    # ufka gore tepe yanliligi
    for h in S.HZ:
        b = {nm: np.median([by[(s, h, key(l))]["Bias_peak_pct"] for s in sites for l in S.LRN]) for nm, key in fam}
        L.append(f"  h={h}: tepe yanliligi medyan %  " + "  ".join(f"{k} {v:+.1f}" for k, v in b.items()))
    L.append("")


def main():
    L, allrows, allmet = [], [], []
    for tag in S.SETS:
        rows, met = run_set(tag)
        if not rows:
            continue
        wcsv(OUT / f"tablo_avkf{SUF}_blok_dm_{tag}.csv", rows)
        if not SUF:
            wcsv(OUT / f"tablo_avkf_metrik_olay_{tag}.csv", met)
        summarize(tag, rows, L)
        if not SUF:
            summarize_events(tag, met, L)
        allrows += rows
        allmet += met
        print(tag, "tamam", flush=True)
    txt = "\n".join(L)
    (OUT / f"ozet_avkf{SUF}_testler.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--temiz":
        MAINM, SUF = "AVKF+SS-c", "_c"
    main()
