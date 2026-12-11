# -*- coding: utf-8 -*-
"""
Gunluk uzun donem akim tahmini: ANN / SVR / GPR x {ham, EMD, VMD, VKF, AVKF}.

Veri: USGS 01554000 Susquehanna River at Sunbury, PA; gunluk ortalama debi,
1937-10-01 .. 2026-10-13 (NWIS daily values servisi, data/usgs_01554000_daily.rdb).
Hedef log(Q); metrikler m^3/s cinsinden (geri donusturulmus).

Sizintisiz kurgu:
  * EMD, VMD, VKF: her koken icin yalnizca gecmis W gunluk pencere ayristirilir.
  * AVKF: nedensel Kalman filtresi (durum-uzayi VKF); parametreler egitimde ML.
  * SVR hiperparametreleri dogrulamada; GPR cekirdek parametreleri egitimde.
  * Egitim kokenleri seyreltilir (stride), dogrulama/test tam.

Asamalar (onbellekli):  python akim_tahmin.py [--refeat] [--refit]
  1. ozellikler -> sonuclar/ozellikler.npz
  2. tahminler  -> sonuclar/tahminler.npz, tablo_metrik.csv/txt, tablo_dm.csv
Gorseller: akim_gorsel.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from avkf import VKFState, fit_ml  # noqa: E402
from vkf import VKFReal  # noqa: E402

DATA = ROOT / "data" / "usgs_01554000_daily.rdb"
OUT = HERE / "sonuclar"
CFS_TO_CMS = 0.028316846592

# ---- kurgu
W = 1096                      # ayristirma penceresi (gun), 3 yil
LAGS = (1, 2, 3, 7, 14)
HORIZONS = (1, 3, 7)
TEST_YEARS = 10
VAL_YEARS = 3
TRAIN_STRIDE = 4
GPR_MAX_TRAIN = 2000
MAX_GAP = 7

# ---- ayristirma ayarlari
EMD_BANDS = 4                 # IMF1, IMF2, IMF3, geri kalan+artik
VMD_K = 4
VMD_ALPHA = 2000.0
VKF_FREQS = (0.0, 1.0 / 365.25, 2.0 / 365.25)
VKF_BWS = (1.0 / 30.0, 1.0 / 730.0, 1.0 / 730.0)   # egilim kesim ~60 gun
AVKF_FREQS = (1.0 / 365.25, 2.0 / 365.25)
AVKF_FIT_DAYS = 365 * 15      # ML uyumu icin egitim sonundan alinan uzunluk

SVR_GRID = ({"C": 1.0, "epsilon": 0.02}, {"C": 10.0, "epsilon": 0.02},
            {"C": 10.0, "epsilon": 0.05}, {"C": 100.0, "epsilon": 0.05})

DECOMPS = ("ham", "EMD", "VMD", "VKF", "AVKF")
LEARNERS = ("ANN", "SVR", "GPR")
MODEL_ORDER = ["Persistence", "AVKF-SS"] + [
    (lrn if d == "ham" else f"{d}-{lrn}") for d in DECOMPS for lrn in LEARNERS]
DM_REF = ("Persistence", "SVR", "AVKF-SS")


# ============================================================== veri ======
def load_daily(path: Path):
    dates, vals = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith("USGS"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4 or parts[3].strip() == "":
                continue
            try:
                v = float(parts[3])
            except ValueError:
                continue
            dates.append(np.datetime64(parts[2]))
            vals.append(v)
    dates = np.array(dates)
    vals = np.array(vals) * CFS_TO_CMS
    full = np.arange(dates[0], dates[-1] + np.timedelta64(1, "D"), dtype="datetime64[D]")
    q = np.full(full.size, np.nan)
    q[(dates - full[0]).astype(int)] = vals
    isn = np.isnan(q)
    n_filled, i = 0, 0
    while i < q.size:
        if not isn[i]:
            i += 1
            continue
        j = i
        while j < q.size and isn[j]:
            j += 1
        if i > 0 and j < q.size and (j - i) <= MAX_GAP:
            q[i:j] = np.interp(np.arange(i, j), [i - 1, j], [q[i - 1], q[j]])
            n_filled += j - i
        i = j
    ok = ~np.isnan(q)
    # en uzun kesintisiz blok
    best = (0, 0)
    start = None
    for k in range(q.size + 1):
        if k < q.size and ok[k]:
            if start is None:
                start = k
        elif start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    q = q[best[0]:best[1]]
    full = full[best[0]:best[1]]
    q = np.maximum(q, 0.01)
    info = dict(start=str(full[0]), end=str(full[-1]), n=int(q.size), n_filled=int(n_filled),
                mean=float(q.mean()), std=float(q.std()), min=float(q.min()), max=float(q.max()),
                median=float(np.median(q)))
    return full, q, info


def splits(n, dates):
    test_start = int(np.searchsorted(dates, dates[-1] - np.timedelta64(365 * TEST_YEARS, "D")))
    val_start = int(np.searchsorted(dates, dates[test_start] - np.timedelta64(365 * VAL_YEARS, "D")))
    return val_start, test_start


def season(dates, idx):
    doy = (dates[idx] - dates[idx].astype("datetime64[Y]")).astype(int) + 1
    ang = 2 * np.pi * doy / 365.25
    return np.column_stack([np.sin(ang), np.cos(ang)])


# ====================================================== ayristirmalar =====
def bands_emd(window):
    from PyEMD import EMD
    imfs = EMD(spline_kind="cubic").emd(window, max_imf=-1)
    k = imfs.shape[0]
    out = np.zeros((window.size, EMD_BANDS))
    for i in range(min(k, EMD_BANDS - 1)):
        out[:, i] = imfs[i]
    out[:, EMD_BANDS - 1] = window - out[:, : EMD_BANDS - 1].sum(axis=1)
    return out


def bands_vmd(window):
    from vmdpy import VMD
    u, _, omega = VMD(window - window.mean(), VMD_ALPHA, 0.0, VMD_K, 0, 1, 1e-7)
    u = u.T[: window.size]
    if u.shape[0] < window.size:
        u = np.vstack([u, np.repeat(u[-1:], window.size - u.shape[0], axis=0)])
    u = u[:, np.argsort(omega[-1])]  # modlar dusuk -> yuksek merkez frekans
    resid = window - u.sum(axis=1)
    return np.column_stack([u, resid])


_VKF_MODEL = None


def bands_vkf(window):
    global _VKF_MODEL
    if _VKF_MODEL is None:
        _VKF_MODEL = VKFReal(W, 1.0, VKF_FREQS, VKF_BWS, p=2)
    comps, _ = _VKF_MODEL.decompose(window)
    return np.column_stack([comps, window - comps.sum(axis=1)])


def lag_feats(bands):
    return np.concatenate([bands[-lag, :] for lag in LAGS])


def _feat_one(series, t, kind):
    window = series[t - W + 1: t + 1]
    if kind == "EMD":
        b = bands_emd(window)
    elif kind == "VMD":
        b = bands_vmd(window)
    else:
        b = bands_vkf(window)
    return lag_feats(b)


def compute_features(series, dates, origins, n_jobs=-1):
    feats = {}
    feats["ham"] = np.vstack([[series[t - lag + 1] for lag in LAGS] for t in origins])
    for kind in ("EMD", "VMD", "VKF"):
        t0 = time.time()
        rows = Parallel(n_jobs=n_jobs, batch_size=64)(
            delayed(_feat_one)(series, int(t), kind) for t in origins)
        feats[kind] = np.vstack(rows)
        print(f"  {kind}: {feats[kind].shape}  {time.time() - t0:.0f} s")
    return feats


def avkf_fit_and_run(series, val_start, horizons, refit=False):
    pfile = OUT / "avkf_parametreler.json"
    if pfile.exists() and not refit:
        p = json.loads(pfile.read_text(encoding="utf-8"))
        p["q_env"] = np.asarray(p["q_env"])
        print("  AVKF parametreleri onbellekten")
    else:
        y_fit = series[max(0, val_start - AVKF_FIT_DAYS): val_start]
        t0 = time.time()
        p = fit_ml(y_fit, AVKF_FREQS, burn=60, verbose=True)
        pfile.write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()},
                                    indent=2), encoding="utf-8")
        print(f"  AVKF ML uyumu {time.time() - t0:.0f} s")
    m = VKFState(AVKF_FREQS, p["q_env"], p["q_slope"], p["q_u"], p["R"], p["phi"], p["rho"])
    run = m.filter(series, horizons=horizons)
    return p, run


# ============================================================ ogreniciler ==
def metrics(obs, pred):
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(obs), 1e-6)) * 100)
    sse = float(np.sum(err**2))
    sst = float(np.sum((obs - obs.mean()) ** 2))
    nse = 1 - sse / sst
    r = float(np.corrcoef(obs, pred)[0, 1])
    oi = 0.5 * (2 - rmse / (obs.max() - obs.min()) - sse / sst)
    kge = 1 - np.sqrt((r - 1) ** 2 + (pred.std() / obs.std() - 1) ** 2 + (pred.mean() / obs.mean() - 1) ** 2)
    hi = obs >= np.quantile(obs, 0.95)
    peak_rmse = float(np.sqrt(np.mean(err[hi] ** 2)))
    peak_bias = float(np.mean(err[hi]) / np.mean(obs[hi]) * 100)
    return dict(RMSE=rmse, MAE=mae, MAPE=mape, NSE=nse, R2=r * r, R=r, OI=oi, KGE=float(kge),
                RMSE_peak=peak_rmse, Bias_peak_pct=peak_bias)


def fit_predict(learner, x_tr, y_tr, x_va, y_va, x_te, seed=42):
    sc = StandardScaler().fit(x_tr)
    x_tr, x_va, x_te = sc.transform(x_tr), sc.transform(x_va), sc.transform(x_te)
    ysc = StandardScaler().fit(y_tr.reshape(-1, 1))
    ytr = ysc.transform(y_tr.reshape(-1, 1)).ravel()
    yva = ysc.transform(y_va.reshape(-1, 1)).ravel()
    info = {}
    if learner == "SVR":
        best = (np.inf, None)
        for par in SVR_GRID:
            m = SVR(kernel="rbf", gamma="scale", **par).fit(x_tr, ytr)
            v = float(np.sqrt(np.mean((m.predict(x_va) - yva) ** 2)))
            if v < best[0]:
                best = (v, par)
        info = dict(params=best[1], val_rmse=best[0])
        m = SVR(kernel="rbf", gamma="scale", **best[1]).fit(np.vstack([x_tr, x_va]), np.concatenate([ytr, yva]))
    elif learner == "ANN":
        # 3 tohumlu topluluk, Adam + erken durdurma (lbfgs tek tohum VMD/EMD ozelliklerinde kararsizdi)
        xa, ya = np.vstack([x_tr, x_va]), np.concatenate([ytr, yva])
        members = [MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=1e-2,
                                max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                batch_size=128, learning_rate_init=1e-3, random_state=seed + k).fit(xa, ya)
                   for k in range(3)]

        class _Ens:
            def predict(self, X):
                return np.mean([mm.predict(X) for mm in members], axis=0)

        m = _Ens()
        info = dict(params="(32,16) relu adam early-stop, 3-seed ensemble")
    elif learner == "GPR":
        rng = np.random.default_rng(seed)
        idx = rng.choice(x_tr.shape[0], size=min(GPR_MAX_TRAIN, x_tr.shape[0]), replace=False)
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.sqrt(x_tr.shape[1]), (1e-1, 1e3)) + \
            WhiteKernel(1e-2, (1e-5, 1.0))
        m = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=0,
                                     random_state=seed).fit(x_tr[idx], ytr[idx])
        info = dict(params=str(m.kernel_), n_train=int(idx.size))
    else:
        raise ValueError(learner)
    pred = ysc.inverse_transform(m.predict(x_te).reshape(-1, 1)).ravel()
    # log uzayinda egitim araligina kirp (pencere sinir etkisi kaynakli uc degerlere karsi)
    lo, hi = y_tr.min() - 0.5, y_tr.max() + 0.5
    n_clip = int(np.sum((pred < lo) | (pred > hi)))
    info["n_clipped"] = n_clip
    return np.clip(pred, lo, hi), info


def diebold_mariano(e1, e2, h):
    d = e1**2 - e2**2
    T = d.size
    dbar = d.mean()
    lag = max(h - 1, 0)
    var = np.mean((d - dbar) ** 2)
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.mean((d[k:] - dbar) * (d[:-k] - dbar))
    dm = dbar / np.sqrt(max(var, 1e-18) / T)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(hln), float(2 * (1 - stats.t.cdf(abs(hln), df=T - 1)))


# ================================================================ main ====
def main():
    t0 = time.time()
    refeat, refit = "--refeat" in sys.argv, "--refit" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    dates, q, info = load_daily(DATA)
    y = np.log(q)
    n = q.size
    val_start, test_start = splits(n, dates)
    print(f"Veri {info['start']} .. {info['end']}  N={n}  dolgu={info['n_filled']}  "
          f"egitim<{dates[val_start]}  dogrulama<{dates[test_start]}  test {dates[test_start]}..")

    max_h = max(HORIZONS)
    all_origins = np.arange(W - 1, n - max_h)
    tr_o = all_origins[all_origins + max_h < val_start][::TRAIN_STRIDE]
    rest = all_origins[all_origins + 1 >= val_start]
    origins = np.concatenate([tr_o, rest])
    print(f"Kokenler: egitim {tr_o.size} (stride {TRAIN_STRIDE}), dogrulama+test {rest.size}")

    ffile = OUT / "ozellikler.npz"
    if ffile.exists() and not refeat:
        z = np.load(ffile, allow_pickle=True)
        if np.array_equal(z["origins"], origins):
            feats = {k: z[f"feat_{k}"] for k in ("ham", "EMD", "VMD", "VKF")}
            print("Ozellikler onbellekten")
        else:
            refeat = True
    if refeat or not ffile.exists():
        print("Pencereli ayristirmalar...")
        feats = compute_features(y, dates, origins)
        np.savez(ffile, origins=origins, **{f"feat_{k}": v for k, v in feats.items()})

    print("AVKF (nedensel durum-uzayi)...")
    p_avkf, run = avkf_fit_and_run(y, val_start, HORIZONS, refit=refit)
    comps = run["comps"]  # egilim, yillik, yari-yillik, AR artik
    feats["AVKF"] = np.vstack([lag_feats(comps[t - 13: t + 1]) for t in origins])

    results, preds, infos, dm_rows = {}, {}, [], []
    obs_store = {}
    for h in HORIZONS:
        tgt = origins + h
        tr_m = tgt < val_start
        va_m = (tgt >= val_start) & (tgt < test_start)
        te_m = tgt >= test_start
        yt = y[tgt]
        obs = q[tgt[te_m]]
        obs_store[h] = (dates[tgt[te_m]], obs)
        seas = season(dates, tgt)
        fc = run["forecasts"][h][origins]
        preds[h] = {}
        preds[h]["Persistence"] = q[origins[te_m]]
        preds[h]["AVKF-SS"] = np.exp(fc[te_m])
        for d in DECOMPS:
            X = feats[d]
            X = np.hstack([X, seas] + ([fc[:, None]] if d == "AVKF" else []))
            for lrn in LEARNERS:
                name = lrn if d == "ham" else f"{d}-{lrn}"
                t1 = time.time()
                pl, inf = fit_predict(lrn, X[tr_m], yt[tr_m], X[va_m], yt[va_m], X[te_m])
                preds[h][name] = np.exp(pl)
                infos.append(dict(horizon=h, model=name, **{k: str(v) for k, v in inf.items()}))
                met = metrics(obs, preds[h][name])
                print(f"  h={h} {name:10s} RMSE={met['RMSE']:7.1f} NSE={met['NSE']:.3f} R2={met['R2']:.3f}  "
                      f"kirp={inf['n_clipped']}  ({time.time() - t1:.0f} s)")
        for name in MODEL_ORDER:
            met = metrics(obs, preds[h][name])
            met.update(model=name, horizon=h, n_test=int(obs.size))
            results[(name, h)] = met
        for name in MODEL_ORDER:
            for ref in DM_REF:
                if name == ref:
                    continue
                dm, p = diebold_mariano(preds[h][name] - obs, preds[h][ref] - obs, h)
                dm_rows.append(dict(horizon=h, model=name, ref=ref, DM=dm, p=p))

    # ---- kaydet
    np.savez(OUT / "tahminler.npz", dates=dates.astype(str), q=q, val_start=val_start, test_start=test_start,
             origins=origins, avkf_comps=comps,
             **{f"obs_h{h}": obs_store[h][1] for h in HORIZONS},
             **{f"obsdate_h{h}": obs_store[h][0].astype(str) for h in HORIZONS},
             **{f"pred_h{h}_{m}": preds[h][m] for h in HORIZONS for m in MODEL_ORDER})
    fields = ["horizon", "model", "n_test", "RMSE", "MAE", "MAPE", "NSE", "R2", "R", "OI", "KGE", "RMSE_peak",
              "Bias_peak_pct"]
    with (OUT / "tablo_metrik.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for h in HORIZONS:
            for m in MODEL_ORDER:
                wr.writerow({k: results[(m, h)][k] for k in fields})
    with (OUT / "tablo_dm.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(dm_rows[0].keys()))
        wr.writeheader()
        wr.writerows(dm_rows)
    with (OUT / "model_bilgi.json").open("w", encoding="utf-8") as f:
        json.dump(dict(info=info, val_start=str(dates[val_start]), test_start=str(dates[test_start]),
                       n_train=int(tr_o.size), n_val=int(va_m.sum()), n_test=int(te_m.sum()),
                       avkf=p_avkf | {"q_env": np.asarray(p_avkf["q_env"]).tolist()}, learners=infos),
                  f, indent=2, default=str)

    lines = [f"Gunluk akim tahmini, USGS 01554000 Sunbury  {info['start']}..{info['end']}  N={n}",
             f"egitim <{dates[val_start]} (stride {TRAIN_STRIDE}, {tr_o.size} koken)  dogrulama {VAL_YEARS} yil  "
             f"test {dates[test_start]}.. ({TEST_YEARS} yil)   hedef log Q, metrikler m3/s", ""]
    hdr = f"{'h':>2} {'Model':10} {'RMSE':>8} {'MAE':>8} {'MAPE%':>7} {'NSE':>7} {'R2':>7} {'OI':>7} {'KGE':>7} {'RMSEpk':>8} {'Biaspk%':>8}"
    lines += [hdr, "-" * len(hdr)]
    for h in HORIZONS:
        for m in MODEL_ORDER:
            r = results[(m, h)]
            lines.append(f"{h:2d} {m:10} {r['RMSE']:8.1f} {r['MAE']:8.1f} {r['MAPE']:7.2f} {r['NSE']:7.3f} "
                         f"{r['R2']:7.3f} {r['OI']:7.3f} {r['KGE']:7.3f} {r['RMSE_peak']:8.1f} {r['Bias_peak_pct']:8.1f}")
        lines.append("")
    lines += ["Diebold-Mariano (kare hata, HLN; DM<0: model referanstan iyi)", f"{'h':>2} {'Model':10} {'ref':12} {'DM':>7} {'p':>7}"]
    for r in dm_rows:
        star = "***" if r["p"] < 0.01 else "**" if r["p"] < 0.05 else "*" if r["p"] < 0.1 else ""
        lines.append(f"{r['horizon']:2d} {r['model']:10} {r['ref']:12} {r['DM']:7.2f} {r['p']:7.3f} {star}")
    text = "\n".join(lines) + "\n"
    (OUT / "tablo_metrik.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Sure {time.time() - t0:.0f} s   ciktilar: {OUT}")


if __name__ == "__main__":
    main()
