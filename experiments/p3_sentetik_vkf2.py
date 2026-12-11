# -*- coding: utf-8 -*-
"""Sentetik deneyde pencereli VKF'nin tahmin deneyindeki yapisi (egilim + yillik + yari yillik; dar/orta/genis bant) ile mevsimsel uc hatasi."""
import csv, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_sentetik_avkf as SA
from vkf import VKFReal
C = SA.P.C
gen = SA._generator()
W = 1096
origins = np.arange(SA.EVAL_START, SA.N_DAYS - 7, SA.ORIGIN_STEP)
rows = []
t0 = time.time()
for s_idx, scen in enumerate(SA.SCENARIOS):
    r = dict(scenario=scen)
    for nm, bws in C.VKF_BW_CANDIDATES.items():
        op = VKFReal(W, 1.0, (0.0, 1.0 / 365.25, 2.0 / 365.25), bws, p=2)
        v = []
        for rep in range(SA.N_REP):
            sim = gen(scen, seed=1000 * s_idx + rep)
            y, seas = sim["y"], sim["seas"]
            est = np.array([float(np.sum(op.decompose(y[t - W + 1: t + 1])[0][-1, 1:])) for t in origins])
            v.append(float(np.sqrt(np.mean((est - seas[origins]) ** 2))))
        r[f"VKF2_{nm}_mean"] = round(float(np.mean(v)), 4); r[f"VKF2_{nm}_sd"] = round(float(np.std(v, ddof=1)), 4)
    rows.append(r); print(r, f"{time.time() - t0:.0f}s", flush=True)
with open(SA.OUT / "tablo_sentetik_vkf2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
