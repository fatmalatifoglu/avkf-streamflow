"""AVKF tables (from p3_avkf_tablolar.py). AVKF_TABLO: folder with ana/, kaydir/, yeni/ (default: ./veri_avkf)."""
import os
from viz import *
TB = Path(os.environ.get('AVKF_TABLO', HERE / 'veri_avkf'))
# AVKF_MODEL: 'AVKF-c' (ANA YONTEM: egitim donemi std'si seviyenin %1'inden kucuk bilesenler ogreniciye verilmez)
#             'AVKF'   (ilk gonderimdeki girdi: dort bilesen her zaman verilir; duyarlilik icin)
MODEL = os.environ.get('AVKF_MODEL', 'AVKF-c')
assert MODEL in ('AVKF', 'AVKF-c')
PFX = '' if MODEL == 'AVKF-c' else 'Submitted_'
DMFILE = 'tablo_dm.csv' if MODEL == 'AVKF' else 'tablo_dm_c.csv'

def mtable(tag):
    return {(r['site'], int(r['horizon']), r['model']): r for r in load_csv(TB / tag / 'tablo_metrik.csv')}

def dmtable(tag):
    D = {}
    for r in load_csv(TB / tag / DMFILE):
        ref = r['reference']
        key = 'Raw' if ref == r['learner'] else ('AVKF-SS' if ref == 'AVKF-SS' else ref.rsplit('-', 1)[0])
        D[(int(r['horizon']), r['site'], r['learner'], key)] = r
    return D
