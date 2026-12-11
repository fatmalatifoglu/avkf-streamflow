# -*- coding: utf-8 -*-
"""Runs the AVKF analysis pipeline step by step (same order in which the results of the paper were produced).

    python run_all.py --list                 show the steps
    python run_all.py --quick                30-second check: one station, ANN only (expected RMSE values are printed below)
    python run_all.py --steps 1,2,3          run selected steps
    python run_all.py --from 5               run step 5 and all later steps
    python run_all.py --n-jobs 4             parallel workers used by the learners (default 2)
    python run_all.py --rain data_rain/yagis folder with the Daymet csv files (step 13)

Steps that find their output files already present skip the finished stations, so an interrupted run can be restarted.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
EXP = HOME / "experiments"
MAIN5 = ["02177000", "06191500", "13317000", "06934500", "01554000"]
NEW3 = ["01646500", "03451500", "12134500"]


def sites(tag):
    if tag == "kaydir":
        return [f"--site={s}={HOME / 'stage1' / 'kaydir'}" for s in MAIN5]
    if tag == "yeni":
        return [f"--site={s}={HOME / 'stage1' / 'yeni' / ('yeni_' + s)}" for s in NEW3]
    return [f"--site={s}={HOME / 'stage1' / 'ana'}" for s in MAIN5]


def build_steps(a):
    nj = ["--n-jobs", str(a.n_jobs)]
    S = []
    S.append(("1  AVKF filter and learners, main set (AVKF+SS, AVKF, selection variant)", [["p3_avkf_vs_cavkf.py", *nj]]))
    S.append(("2  Component screening (selected AVKF), main set", [["p3_clean.py"]]))
    S.append(("3  AVKF on the shifted decade and the three additional catchments", [["p3_avkf_set.py", "--tag", "kaydir", *sites("kaydir"), *nj], ["p3_avkf_set.py", "--tag", "yeni", *sites("yeni"), *nj]]))
    S.append(("4  Component screening on the confirmation sets", [["p3_clean_set.py", "--tag", "kaydir", *sites("kaydir"), *nj], ["p3_clean_set.py", "--tag", "yeni", *sites("yeni"), *nj]]))
    S.append(("5  Validation-tuned noise parameters (AVKF-VT) and parameter sensitivity",
              [["p3_avkf_vt.py", "--stage", st, "--tag", t, *sites(t), *nj] for st in ("sec", "ogren") for t in ("ana", "kaydir", "yeni")] + [["p3_vt_ozet.py"]]))
    S.append(("6  Tables in the common format (metrics, DM, forecasts)", [["p3_avkf_tablolar.py"]]))
    S.append(("7  Tests and event scores (HLN-DM, BH, Holm, block bootstrap, Wilson)", [["p3_testler_avkf.py"], ["p3_testler_avkf.py", "--temiz"]]))
    S.append(("8  Case tables and summary comparisons", [["p3_analiz.py"], ["p3_analiz_set.py"]]))
    S.append(("9  Input ablation and seed repetitions (ANN, main set)", [["p3_ablasyon_avkf.py"], ["p3_ablasyon_ozet.py"]]))
    S.append(("10 AVKF plus raw lags control", [["p3_avkf_plus_raw.py"], ["p3_plusraw_ozet.py"]]))
    S.append(("11 Synthetic experiment (AVKF and windowed VKF)", [["p3_sentetik_avkf.py"], ["p3_sentetik_vkf2.py"]]))
    S.append(("12 Prediction intervals and missing observations", [["p3_yapisal.py"], ["p3_yapisal_ded.py"], ["p3_yapisal_ozet.py"]]))
    S.append(("13 Precipitation and temperature inputs (needs the Daymet csv files)", [["p3_yagis.py", "--yagis", str(Path(a.rain).resolve())], ["p3_yagis_ozet.py"]]))
    S.append(("14 Extra checks: peak weighting, gradient boosting, learner sensitivity, smearing, 14-day horizon", [["p3_ek_kontroller.py"], ["p3_ek2.py"]]))
    S.append(("15 Run time per forecast origin (run this on your own machine)", [["p3_sure.py"]]))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", default="")
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--rain", default=str(HOME / "data_rain" / "yagis"))
    a = ap.parse_args()
    env = {**os.environ, "AVKF_HOME": str(HOME)}
    (HOME / "results").mkdir(exist_ok=True)
    if a.quick:
        print("Expected (Chattooga 02177000, ANN, RMSE in m3/s):  h=1 AVKF+SS 13.434 / Raw 13.482;  h=3 16.343 / 16.425;  h=7 17.106 / 17.108")
        subprocess.run([sys.executable, str(EXP / "p3_avkf_vs_cavkf.py"), "--stations", "02177000", "--learners", "ANN", "--n-jobs", "1"], env=env, check=True, cwd=str(EXP))
        return
    steps = build_steps(a)
    if a.list:
        for t, _ in steps:
            print(t)
        return
    pick = {int(x) for x in a.steps.split(",") if x} or {int(t.split()[0]) for t, _ in steps if int(t.split()[0]) >= a.start}
    for t, cmds in steps:
        n = int(t.split()[0])
        if n not in pick:
            continue
        print(f"\n=== step {t}", flush=True)
        for c in cmds:
            print(">>", " ".join(c[:3]), "...", flush=True)
            subprocess.run([sys.executable, str(EXP / c[0]), *c[1:]], env=env, check=True, cwd=str(EXP))


if __name__ == "__main__":
    main()
