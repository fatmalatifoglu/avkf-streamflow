# -*- coding: utf-8 -*-
"""
Upgraded Synthetic Experiment:
  Scenarios (6 independent replicates x 11,000 days each):
    S1_constant       : harmonic seasonal cycle with constant amplitudes
    S2_drifting_amp   : 40% interannual amplitude modulation
    S3_abrupt_shift   : abrupt seasonal regime shift at day 6,900 (post-calibration)
    S4_asymmetric_snow: MISSPECIFIED non-sinusoidal skewed snowmelt pulse with random
                        annual snowpack (+/-35%) and melt-date jitter (+/-12 days)
    S5_drifting_phase : MISSPECIFIED progressive 25-day earlier shift of seasonal peak
                        (instantaneous frequency != 2*pi/365.25)

  EMD selection:
    EMD_blind  : realistic truth-free selection via zero-crossing period in [75, 550] days
    EMD_oracle : truth-informed correlation selection (shows exact oracle optimism)

  Outputs:
    revizyon_v2/sonuclar/tablo_sentetik_v2.csv / .txt
    revizyon_v2/sonuclar/sentetik_v2_ornekler.npz
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ravkf import RAVKFParams, RobustCausalAVKF  # noqa: E402
from vkf import VKFReal  # noqa: E402

OUT = HERE / "sonuclar"
OUT.mkdir(parents=True, exist_ok=True)

N_DAYS = 11000
FIT_DAYS = 3650
EVAL_START = 4500
ORIGIN_STEP = 90
W = 1096
N_REP = 6

SCENARIOS = (
    "S1_constant",
    "S2_drifting_amp",
    "S3_abrupt_shift",
    "S4_asymmetric_snow",
    "S5_drifting_phase",
)


def generate_series(scenario: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(N_DAYS, dtype=float)

    # 1. Mean-reverting Ornstein-Uhlenbeck storage level
    theta_ou = 0.003
    sig_ou = 0.35 * np.sqrt(2.0 * theta_ou)
    level = np.zeros(N_DAYS)
    for i in range(1, N_DAYS):
        level[i] = (1.0 - theta_ou) * level[i - 1] + sig_ou * rng.normal()

    # 2. Seasonal component (true target to recover at window endpoint t)
    w1 = 2.0 * np.pi / 365.25
    w2 = 4.0 * np.pi / 365.25
    if scenario == "S1_constant":
        seas = 0.70 * np.cos(w1 * t - 0.5) + 0.27 * np.cos(w2 * t - 1.1)
    elif scenario == "S2_drifting_amp":
        a1 = 0.70 * (1.0 + 0.40 * np.sin(2.0 * np.pi * t / (365.25 * 6.0)))
        a2 = 0.27 * (1.0 + 0.40 * np.cos(2.0 * np.pi * t / (365.25 * 4.7)))
        seas = a1 * np.cos(w1 * t - 0.5) + a2 * np.cos(w2 * t - 1.1)
    elif scenario == "S3_abrupt_shift":
        a1 = np.where(t < 6900, 0.70, 1.10)
        a2 = np.where(t < 6900, 0.27, 0.05)
        ph_shift = np.where(t < 6900, -0.5, -0.95)
        seas = a1 * np.cos(w1 * t + ph_shift) + a2 * np.cos(w2 * t - 1.1)
    elif scenario == "S4_asymmetric_snow":
        # Non-sinusoidal skewed snowmelt pulse + year-to-year snowpack & timing jitter
        n_yr = int(np.ceil(N_DAYS / 365.25)) + 2
        amp_yr = 1.15 * np.clip(1.0 + 0.35 * rng.normal(size=n_yr), 0.45, 1.75)
        peak_doy = 155.0 + rng.uniform(-12.0, 12.0, size=n_yr)
        seas = np.zeros(N_DAYS)
        for yr in range(n_yr):
            center = yr * 365.25 + peak_doy[yr]
            dt = t - center
            # Asymmetric snowmelt kernel: fast 22-day rise, slow 58-day recession
            sig = np.where(dt < 0.0, 22.0, 58.0)
            pulse = amp_yr[yr] * np.exp(-0.5 * (dt / sig) ** 2)
            seas += pulse
        seas -= np.mean(seas[:FIT_DAYS])
    elif scenario == "S5_drifting_phase":
        # Progressive 28-day shift in seasonal timing + non-pure harmonic shape
        shift_days = np.where(t < FIT_DAYS, 0.0, 28.0 * (t - FIT_DAYS) / (N_DAYS - FIT_DAYS))
        tau = t + shift_days
        seas = (
            0.70 * np.cos(w1 * tau - 0.5)
            + 0.27 * np.cos(w2 * tau - 1.1)
            + 0.14 * np.cos(3.0 * w1 * tau - 0.2)
        )
    else:
        raise ValueError(scenario)

    # 3. AR(1) + heavy-tailed exponential flood pulses + measurement noise
    ar = np.zeros(N_DAYS)
    flood = np.zeros(N_DAYS)
    for i in range(1, N_DAYS):
        ar[i] = 0.85 * ar[i - 1] + 0.12 * rng.normal()
        jump = rng.exponential(0.60) if rng.random() < 0.05 else 0.0
        flood[i] = 0.80 * flood[i - 1] + jump
    flood -= np.mean(flood[:FIT_DAYS])
    noise = 0.05 * rng.normal(size=N_DAYS)

    y = level + seas + ar + flood + noise
    return {"y": y, "level": level, "seas": seas}


def emd_seasonal_endpoint(window: np.ndarray, true_seas_win: np.ndarray) -> tuple[float, float]:
    """Returns (blind_endpoint, oracle_endpoint) for seasonal reconstruction from EMD."""
    from PyEMD import EMD

    imfs = EMD(spline_kind="cubic").emd(window, max_imf=-1)
    # Blind (truth-free): sum IMFs whose mean zero-crossing period lies in [75, 550] days
    blind_val = 0.0
    for imf in imfs:
        imf_c = imf - imf.mean()
        zc = np.sum(imf_c[:-1] * imf_c[1:] < 0)
        if zc >= 2:
            period_est = 2.0 * window.size / zc
            if 75.0 <= period_est <= 550.0:
                blind_val += float(imf[-1])

    # Oracle (truth-assisted): sum IMFs correlated with true_seas_win (r > 0.25) or best single IMF
    corrs = []
    for imf in imfs:
        if np.std(imf) < 1e-8:
            corrs.append(-1.0)
        else:
            corrs.append(float(np.corrcoef(imf, true_seas_win)[0, 1]))
    sel = [i for i, r in enumerate(corrs) if r > 0.25]
    if not sel:
        sel = [int(np.argmax(corrs))]
    oracle_val = float(sum(imfs[i, -1] for i in sel))
    return blind_val, oracle_val


def vmd_seasonal_endpoint(window: np.ndarray) -> float:
    """Truth-free VMD seasonal sum: modes with center frequency in [0.5/365.25, 4.5/365.25]."""
    from vmdpy import VMD

    u, _, omega = VMD(window - window.mean(), 2000.0, 0.0, 4, 0, 1, 1e-6)
    u = u.T[: window.size]
    f_final = omega[-1]  # cycles/day (vmdpy omega in [0, 0.5])
    keep = [k for k in range(u.shape[1]) if (0.5 / 365.25) <= f_final[k] <= (4.5 / 365.25)]
    if not keep:
        keep = [int(np.argmin(np.abs(f_final - 1.0 / 365.25)))]
    return float(np.sum(u[-1, keep]))


def run_synthetic():
    t0 = time.time()
    vkf_win = VKFReal(
        W,
        1.0,
        (0.0, 1.0 / 365.25, 2.0 / 365.25, 3.0 / 365.25, 4.0 / 365.25),
        (1.0 / 30.0, 1.0 / 730.0, 1.0 / 730.0, 1.0 / 730.0, 1.0 / 730.0),
        p=2,
    )
    origins = np.arange(EVAL_START, N_DAYS - 7, ORIGIN_STEP)
    rows = []
    traces = {}

    for s_idx, scen in enumerate(SCENARIOS):
        rep_metrics = {
            k: []
            for k in (
                "RAVKF_seas",
                "VKF_seas",
                "VMD_seas",
                "EMD_blind_seas",
                "EMD_oracle_seas",
                "RAVKF_fc7",
                "VKF_fc7",
                "Pers_fc7",
            )
        }
        for rep in range(N_REP):
            sim = generate_series(scen, seed=1000 * s_idx + rep)
            y, seas_true = sim["y"], sim["seas"]

            # Calibrate RAVKF strictly on y[:FIT_DAYS]
            rav = RobustCausalAVKF(
                RAVKFParams(tau_base=60.0, tau_soil=15.0, tau_env=365.25 * 0.85, c_pos=1.5)
            ).fit_training(y[:FIT_DAYS])
            rrun = rav.filter(y, horizons=(7,))

            est_rav = rrun["seas"][origins]
            est_vkf = np.zeros(origins.size)
            est_vmd = np.zeros(origins.size)
            est_emd_b = np.zeros(origins.size)
            est_emd_o = np.zeros(origins.size)
            fc7_vkf = np.zeros(origins.size)

            for i, t in enumerate(origins):
                w = y[t - W + 1 : t + 1]
                sw = seas_true[t - W + 1 : t + 1]
                comps_v, envs_v = vkf_win.decompose(w)
                est_vkf[i] = float(np.sum(comps_v[-1, 1:]))
                fc7_vkf[i] = vkf_win.extrapolate(envs_v, 7)
                est_vmd[i] = vmd_seasonal_endpoint(w)
                eb, eo = emd_seasonal_endpoint(w, sw)
                est_emd_b[i], est_emd_o[i] = eb, eo

            s_obs = seas_true[origins]
            y_obs7 = y[origins + 7]
            rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
            rep_metrics["RAVKF_seas"].append(rmse(est_rav, s_obs))
            rep_metrics["VKF_seas"].append(rmse(est_vkf, s_obs))
            rep_metrics["VMD_seas"].append(rmse(est_vmd, s_obs))
            rep_metrics["EMD_blind_seas"].append(rmse(est_emd_b, s_obs))
            rep_metrics["EMD_oracle_seas"].append(rmse(est_emd_o, s_obs))
            rep_metrics["RAVKF_fc7"].append(rmse(rrun["fc_ss"][7][origins], y_obs7))
            rep_metrics["VKF_fc7"].append(rmse(fc7_vkf, y_obs7))
            rep_metrics["Pers_fc7"].append(rmse(y[origins], y_obs7))

            if rep == 0:
                traces[f"{scen}_origins"] = origins
                traces[f"{scen}_true"] = s_obs
                traces[f"{scen}_ravkf"] = est_rav
                traces[f"{scen}_vkf"] = est_vkf
                traces[f"{scen}_emd_blind"] = est_emd_b

        row = {"scenario": scen}
        for k, vals in rep_metrics.items():
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4)
        rows.append(row)
        print(
            f"  {scen:20s} | Seasonal RMSE: RAVKF={row['RAVKF_seas_mean']:.3f}  "
            f"VKF={row['VKF_seas_mean']:.3f}  VMD={row['VMD_seas_mean']:.3f}  "
            f"EMD_blind={row['EMD_blind_seas_mean']:.3f} (oracle={row['EMD_oracle_seas_mean']:.3f}) | "
            f"7d: RAVKF={row['RAVKF_fc7_mean']:.3f} Pers={row['Pers_fc7_mean']:.3f}",
            flush=True,
        )

    with (OUT / "tablo_sentetik_v2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    txt = ["=== UPGRADED SYNTHETIC BENCHMARK (MISSPECIFIED + BLIND EMD) ===", ""]
    for r in rows:
        txt.append(
            f"{r['scenario']:20s} | RAVKF {r['RAVKF_seas_mean']:.3f}({r['RAVKF_seas_sd']:.3f}) | "
            f"VKF {r['VKF_seas_mean']:.3f}({r['VKF_seas_sd']:.3f}) | "
            f"VMD {r['VMD_seas_mean']:.3f}({r['VMD_seas_sd']:.3f}) | "
            f"EMD_blind {r['EMD_blind_seas_mean']:.3f}({r['EMD_blind_seas_sd']:.3f}) | "
            f"EMD_oracle {r['EMD_oracle_seas_mean']:.3f}({r['EMD_oracle_seas_sd']:.3f}) | "
            f"7d RAVKF {r['RAVKF_fc7_mean']:.3f} vs VKF {r['VKF_fc7_mean']:.3f} vs Pers {r['Pers_fc7_mean']:.3f}"
        )
    (OUT / "tablo_sentetik_v2.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    np.savez(OUT / "sentetik_v2_ornekler.npz", **traces)
    print(f"Synthetic v2 complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_synthetic()
