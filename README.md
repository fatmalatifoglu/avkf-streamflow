# Causal Adaptive Vold-Kalman Filtering (AVKF) for daily streamflow forecasting: code

This repository contains the code, the input data and the intermediate files needed to reproduce the analyses of the article
"Causal adaptive Vold-Kalman filtering for daily streamflow forecasting: a leakage-free multi-catchment comparison with window-based signal decomposition"
(L. Latifoğlu and F. Latifoğlu), *Stochastic Environmental Research and Risk Assessment* (2026), https://doi.org/10.1007/s00477-026-03435-4. 

## Layout

| Folder | Content |
|---|---|
| `core/` | The filters and the benchmark code. `avkf.py` (AVKF state-space filter, `VKFState`), `avkf_fast.py` (maximum-likelihood fit), `vkf.py` (windowed two-sided Vold-Kalman filter), `akim_gunluk/akim_tahmin.py` (Sunbury pipeline), `revizyon_v2/coklu_istasyon_deney.py` (learners, EMD, VMD, windowed VKF, harmonic regression, metrics), `ravkf.py`, `ard_gpr.py`, `sentetik_yanlis_belirtim.py` (synthetic generator), `data/` (USGS daily discharge, five main stations, and `indir_usgs.py`). |
| `experiments/` | The analysis scripts of the revision (`p3_*.py`). All paths are relative to this folder. |
| `stage1/` | Outputs of the first benchmark stage that the revision builds on: per-station origins, splits and the saved forecasts of Raw, HarmReg, EMD, VMD and VKF inputs (`istasyon_*.npz`), the windowed EMD/VMD/VKF feature caches (`cache/windowed_*.npz`) and the AVKF noise parameters of the main set (`params/avkf_*.json`). They were produced by `core/revizyon_v2/coklu_istasyon_deney.py`; recomputing them takes days, so they are shipped. `ana` = main set (test 2016 to 2026), `kaydir` = shifted decade (test 2006 to 2016), `yeni` = three additional catchments. |
| `data_rain/` | Daymet V4 basin-mean precipitation and temperature (`yagis/yagis_<station>.csv`) and the basin polygons; `yagis_indir.py` downloads them again (internet needed, 10 to 25 minutes). |
| `figures/` | Scripts and plotting data of all figures of the article. `python figures/avkf_hepsini_uret.py` writes them to `AVKF_CIKTI` (default `yeni_sekiller/`). |
| `summaries/` | The result tables and text summaries that the article was written from. Use them to check your own run. |
| `results/` | Empty; all experiment outputs are written here. |
| `run_all.py` | Runs the steps below in order. |

## Installation

Python 3.11 or newer (tested with 3.12 and 3.13). `pip install -r requirements.txt`. No GPU is needed. On Windows use the same commands in the Anaconda prompt.

## Quick check (about 30 seconds)

```
python run_all.py --quick
```
It runs the AVKF filter and the ANN learner for Chattooga (02177000) and must print RMSE (m3/s) of 13.434 (AVKF+SS), 16.343 and 17.106 at 1, 3 and 7 days, against 13.482, 16.425 and 17.108 for raw lags. These values were reproduced exactly on a clean copy of this folder.

## Full pipeline

`python run_all.py --list` shows the steps; `--steps 1,2` runs selected ones; `--from 7` runs step 7 and later; `--n-jobs 4` sets the number of parallel workers. Finished stations are skipped when a run is restarted.

| Step | Script(s) | Produces |
|---|---|---|
| 1 | `p3_avkf_vs_cavkf.py` | AVKF filter, learners (ANN, SVR, ARD-GPR), main set |
| 2 | `p3_clean.py` | Selected AVKF (components with training standard deviation below 1% of the level are not passed to the learner) |
| 3, 4 | `p3_avkf_set.py`, `p3_clean_set.py` | The same for the shifted decade and the three additional catchments |
| 5 | `p3_avkf_vt.py`, `p3_vt_ozet.py` | Validation-tuned noise parameters, profile over R (Table 10, Fig. 12) |
| 6, 7 | `p3_avkf_tablolar.py`, `p3_testler_avkf.py` | Common tables, HLN-DM, Benjamini-Hochberg, Holm, 45-day block bootstrap, event scores with Wilson intervals |
| 8 | `p3_analiz.py`, `p3_analiz_set.py` | Case tables and median RMSE changes (Tables 5, 6) |
| 9 | `p3_ablasyon_avkf.py`, `p3_ablasyon_ozet.py` | Input ablation and ten seeds (Table 8, Fig. 10) |
| 10 | `p3_avkf_plus_raw.py`, `p3_plusraw_ozet.py` | AVKF plus raw lags control |
| 11 | `p3_sentetik_avkf.py`, `p3_sentetik_vkf2.py` | Synthetic experiment (Table 9, Fig. 11) |
| 12 | `p3_yapisal*.py` | Prediction intervals and missing observations |
| 13 | `p3_yagis.py`, `p3_yagis_ozet.py` | Precipitation and temperature inputs (Table 12, Fig. 13) |
| 14 | `p3_ek_kontroller.py`, `p3_ek2.py` | Peak-weighted training, gradient boosting, learner sensitivity, smearing, 14-day horizon (Table 13) |
| 15 | `p3_sure.py` | Run time per forecast origin on one core (Table 11). The times in the article were measured on a single core of an Intel Core i7-12700H with Python 3.12. Absolute times depend on the computer; the ratios between the methods are what the article compares. |

Results are deterministic given the seeds in the scripts (learners use fixed seeds); small differences of the last digits can arise from library versions.
The steps are run in this order because later steps read the files that earlier ones write into `results/`. Step 13 needs the files in `data_rain/yagis/`.

## Protocol in brief

Windowed references (EMD, VMD, windowed VKF) are re-decomposed at every forecast origin on the last 1,096 days; AVKF is a causal recursion. Noise parameters are estimated by maximum likelihood on the 15 years before the validation period only. Training, validation (3 years) and test (10 years) periods do not overlap; the horizon is 1, 3 and 7 days on ln Q; hyperparameters are tuned on the validation years only. No model variant was selected on test performance, and every variant that was tried is reported in the article or its supplementary material.

## Notes

- File names and comments inside some scripts are in Turkish (`ana` = main, `kaydir` = shifted, `yeni` = new, `yagis` = precipitation, `sure` = run time, `tohum` = seed, `ablasyon` = ablation).
- Earlier variants (C-AVKF, R-AVKF) remain in `core/revizyon_v2/ravkf.py` and in the summary tables because they were part of an earlier version of the manuscript; they are not used in the published article apart from one sentence in the limitations.
- Data sources: USGS National Water Information System (daily discharge), Daymet V4 R1 (ORNL DAAC), basin polygons from the USGS Network Linked Data Index.

## Data sources and terms of use

- Daily discharge: U.S. Geological Survey National Water Information System, https://doi.org/10.5066/F7P55KJN (public domain). The most recent values are provisional and may be revised by the USGS. `core/data/indir_usgs.py` downloads the series again.
- Precipitation and temperature: Daymet Version 4 R1, ORNL DAAC, https://doi.org/10.3334/ORNLDAAC/2129. Please cite Thornton et al. (2021, 2022) when you use these data.
- Basin polygons: USGS Network Linked Data Index, https://api.water.usgs.gov/nldi.

## Citation

If you use this code, please cite the article:

> Latifoğlu L, Latifoğlu F (2026) Causal adaptive Vold-Kalman filtering for daily streamflow forecasting: a leakage-free multi-catchment comparison with window-based signal decomposition. Stoch Environ Res Risk Assess. https://doi.org/10.1007/s00477-026-03435-4

Code and data: https://github.com/fatmalatifoglu/avkf-streamflow

Machine-readable citation metadata are in `CITATION.cff`.

## Licence

The code is released under the MIT licence (see `LICENSE`). The data files keep the terms of their original providers listed above.

## Contact

Fatma Latifoğlu, Department of Biomedical Engineering, Erciyes University, Kayseri, Türkiye (flatifoglu@erciyes.edu.tr).
