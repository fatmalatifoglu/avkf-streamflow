# -*- coding: utf-8 -*-
"""
Revize sentetik deneyde (sentetik_yanlis_belirtim.py: 5 senaryo x 6 tekrar, ayni uretec ve tohumlar) AVKF.
Her seride AVKF parametreleri ilk FIT_DAYS gunde ML ile uydurulur (gercek veri hattiyla ayni: avkf_fast.fit_fast, burn=60), sonra nedensel filtre.
Olcut: orijinlerde (EVAL_START'tan itibaren 90 gunde bir) mevsimsel bilesen kestirimi (yillik + yari yillik harmonik) ile gercek mevsimsel bilesen
arasindaki RMSE; ayrica AVKF-SS 7 gunluk tahmin RMSE'si. Uretec fonksiyonu kullanicinin dosyasindan kaynak olarak alinir (birebir ayni).
Denetim: Persistence 7 gunluk RMSE'si kayitli tablo_sentetik_v2.csv ile ayni cikmali.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P  # noqa: E402
import avkf_fast  # noqa: E402
from avkf import VKFState  # noqa: E402

A = P.A
SRC = P.SP / "core/revizyon_v2/sentetik_yanlis_belirtim.py"
STORED = P.SP / "stage1/ana/tablo_sentetik_v2.csv"
OUT = P.OUT / "sentetik"
N_DAYS, FIT_DAYS, EVAL_START, ORIGIN_STEP, N_REP = 11000, 3650, 4500, 90, 6
SCENARIOS = ("S1_constant", "S2_drifting_amp", "S3_abrupt_shift", "S4_asymmetric_snow", "S5_drifting_phase")


def _generator():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("N_DAYS", "FIT_DAYS", "EVAL_START", "ORIGIN_STEP", "N_REP"):
            consts[node.targets[0].id] = ast.literal_eval(node.value)
    assert consts == dict(N_DAYS=N_DAYS, FIT_DAYS=FIT_DAYS, EVAL_START=EVAL_START, ORIGIN_STEP=ORIGIN_STEP, N_REP=N_REP), consts
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_series")
    ns = {"np": np, **consts}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), ns)
    return ns["generate_series"]


def one(s_idx, scen, rep):
    gen = _generator()
    sim = gen(scen, seed=1000 * s_idx + rep)
    y, seas = sim["y"], sim["seas"]
    origins = np.arange(EVAL_START, N_DAYS - 7, ORIGIN_STEP)
    t0 = time.time()
    p = avkf_fast.fit_fast(y[:FIT_DAYS], A.AVKF_FREQS, burn=60)
    fit_s = time.time() - t0
    m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"]), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
    run = m.filter(y, horizons=(7,))
    est = run["comps"][:, 1] + run["comps"][:, 2]
    rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
    return dict(scenario=scen, rep=rep, AVKF_seas=rm(est[origins], seas[origins]), AVKF_fc7=rm(run["forecasts"][7][origins], y[origins + 7]),
                Pers_fc7=rm(y[origins], y[origins + 7]), q_env_annual=float(p["q_env"][0]), q_env_semi=float(p["q_env"][1]), q_u=float(p["q_u"]),
                q_slope=float(p["q_slope"]), R=float(p["R"]), fit_s=fit_s,
                origins=origins, true=seas[origins], est=est[origins])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=2)(delayed(one)(si, sc, r) for si, sc in enumerate(SCENARIOS) for r in range(N_REP))
    stored = {r["scenario"]: r for r in csv.DictReader(open(STORED, encoding="utf-8"))}
    rows, L, traces = [], [], {}
    L.append("Mevsimsel bilesenin orijindeki kestirim hatasi (RMSE, ln birimi), 6 tekrarin ortalamasi (SS). AVKF bu kosudan; digerleri kayitli tablo_sentetik_v2.csv'den.")
    L.append(f"{'senaryo':20s} {'AVKF':16s} {'C-AVKF':16s} {'VMD':16s} {'EMD (kor)':16s} {'EMD (kahin)':16s} {'pencereli VKF':16s} | 7 gun tahmin: AVKF-SS, Persistence | q_env yillik (medyan)")
    for sc in SCENARIOS:
        d = [r for r in res if r["scenario"] == sc]
        s = stored[sc]
        a = np.array([r["AVKF_seas"] for r in d]); f7 = np.array([r["AVKF_fc7"] for r in d]); pe = np.array([r["Pers_fc7"] for r in d])
        chk = abs(pe.mean() - float(s["Pers_fc7_mean"]))
        assert chk < 6e-5, (sc, pe.mean(), s["Pers_fc7_mean"])
        row = dict(scenario=sc, AVKF_seas_mean=round(float(a.mean()), 4), AVKF_seas_sd=round(float(a.std()), 4), AVKF_fc7_mean=round(float(f7.mean()), 4), AVKF_fc7_sd=round(float(f7.std()), 4),
                   Pers_fc7_mean_check=round(float(pe.mean()), 4), q_env_annual_median=float(np.median([r["q_env_annual"] for r in d])),
                   q_env_semi_median=float(np.median([r["q_env_semi"] for r in d])), q_u_median=float(np.median([r["q_u"] for r in d])), R_median=float(np.median([r["R"] for r in d])),
                   **{k: s[k] for k in s if k != "scenario"})
        rows.append(row)
        L.append(f"{sc:20s} {a.mean():.3f} ({a.std():.3f})   {float(s['RAVKF_seas_mean']):.3f} ({float(s['RAVKF_seas_sd']):.3f})   {float(s['VMD_seas_mean']):.3f} ({float(s['VMD_seas_sd']):.3f})   "
                 f"{float(s['EMD_blind_seas_mean']):.3f} ({float(s['EMD_blind_seas_sd']):.3f})   {float(s['EMD_oracle_seas_mean']):.3f} ({float(s['EMD_oracle_seas_sd']):.3f})   "
                 f"{float(s['VKF_seas_mean']):.3f} ({float(s['VKF_seas_sd']):.3f})   | {f7.mean():.3f}, {pe.mean():.3f} (kayitli {float(s['Pers_fc7_mean']):.3f}) | {row['q_env_annual_median']:.1e}")
        r0 = next(r for r in d if r["rep"] == 0)
        traces[f"{sc}_origins"], traces[f"{sc}_true"], traces[f"{sc}_avkf"] = r0["origins"], r0["true"], r0["est"]
    with open(OUT / "tablo_sentetik_avkf.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(OUT / "sentetik_avkf_izler.npz", **traces)
    (OUT / "sentetik_avkf_tekrarlar.json").write_text(json.dumps([{k: v for k, v in r.items() if k not in ("origins", "true", "est")} for r in res], indent=1))
    txt = "\n".join(L)
    (OUT / "ozet_sentetik_avkf.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("ML uyum suresi medyan", round(float(np.median([r["fit_s"] for r in res])), 1), "s")


if __name__ == "__main__":
    main()
