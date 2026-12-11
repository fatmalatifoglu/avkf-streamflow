"""Generates the figures of the revised manuscript (selected AVKF version): map, regimes, protocol timeline, adaptation, skill heatmap, robustness,
    DM significance, performance diagrams, Q95 bias, ablation, synthetic experiment, R profile, rain experiment.
    set AVKF_TABLO=...\\veri_avkf      (istege bagli; varsayilan: bu klasordeki veri_avkf)
    set AVKF_CIKTI=...\\avkf_sekiller  (istege bagli)
    set AVKF_MODEL=AVKF                (istege bagli: ilk gonderimdeki dort bilesenli girdi; dosya adlari Submitted_ ile baslar,
                                        yalniz Fig04, 05, 06, 06b, 07, 14 uretilir)
    python avkf_hepsini_uret.py
Gerekli: numpy, matplotlib."""
import os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
main = os.environ.get('AVKF_MODEL', 'AVKF-c') == 'AVKF-c'
scripts = ['fig_avkf_ab', 'fig_avkf_flood', 'fig_avkf_bias', 'fig_avkf_robust'] + (['fig_avkf_timeline', 'fig_avkf_adapt', 'fig_avkf_ablation', 'fig_avkf_map', 'fig_avkf_regimes', 'fig_avkf_synth', 'fig_avkf_rain', 'fig_rprofile'] if main else [])
for s in scripts:
    print('>>', s, flush=True)
    subprocess.run([sys.executable, str(HERE / (s + '.py'))], check=True)
