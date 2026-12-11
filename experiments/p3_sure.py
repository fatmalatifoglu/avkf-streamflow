# -*- coding: utf-8 -*-
"""Calisma suresi: ayni makine, tek is parcacigi. Kokene (tahmin anina) dusen ayristirma maliyeti."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_avkf_vs_cavkf as P
import p3_analiz_set as S
from avkf import VKFState
from ravkf import FastWindowedVKF, causal_harmonic_regression
from vkf import VKFReal
import inspect
A, C = P.A, P.C
rows = []
for sid in ("01554000", "06191500", "02177000"):
    z = np.load(S.SETS["ana"]["res"](sid) / f"istasyon_{sid}.npz", allow_pickle=True)
    q = np.asarray(z["q"], float); y = np.log(q); n = y.size; vs = int(z["val_start"])
    rng = np.random.default_rng(1); org = np.sort(rng.choice(np.arange(C.W + 20, n - 8), 40, replace=False))
    C._emd_one(y, int(org[0])); C._vmd_one(y, int(org[0]))
    t0 = time.perf_counter(); [C._emd_one(y, int(t)) for t in org]; emd = (time.perf_counter() - t0) / org.size
    t0 = time.perf_counter(); [C._vmd_one(y, int(t)) for t in org]; vmd = (time.perf_counter() - t0) / org.size
    # iki tarafli VKF: pencere basina dogrudan cozum (seyrek LU hazir) ve onceden hesaplanmis operatorle
    t0 = time.perf_counter(); op = FastWindowedVKF(W=C.W, bws=C.VKF_BW_CANDIDATES["medium"], lags=C.LAGS); build = time.perf_counter() - t0
    allo = np.arange(C.W + 20, n - 8)
    t0 = time.perf_counter(); op.transform_origins(y, allo); vkf_fast = (time.perf_counter() - t0) / allo.size
    p = json.loads((P.PARAMS / f"avkf_{sid}.json").read_text())
    m = VKFState(A.AVKF_FREQS, np.asarray(p["q_env"], float), p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
    t0 = time.perf_counter(); m.filter(y, horizons=A.HORIZONS); avkf = (time.perf_counter() - t0) / n
    t0 = time.perf_counter(); causal_harmonic_regression(y, vs, horizons=A.HORIZONS); hr = time.perf_counter() - t0
    import avkf_fast
    yfit = y[vs - int(15 * 365.25): vs]
    t0 = time.perf_counter(); avkf_fast.fit_fast(yfit, A.AVKF_FREQS); fit = time.perf_counter() - t0
    rows.append(dict(site=sid, station=S.NAMES[sid], n_days=n, EMD_ms_per_origin=1e3 * emd, VMD_ms_per_origin=1e3 * vmd, VKF_operator_build_s=build,
                     VKF_ms_per_origin=1e3 * vkf_fast, AVKF_ms_per_day=1e3 * avkf, AVKF_ML_fit_s=fit, HarmReg_fit_s=hr))
    print(rows[-1], flush=True)
out = P.OUT / "ek_kontrol"; out.mkdir(exist_ok=True)
with open(out / "tablo_sure.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
