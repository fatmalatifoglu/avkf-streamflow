import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgrid import *
from avkf_veri import *
M = mtable('ana')

# ---- skill heatmap: RMSE change vs. the same learner on raw lags
def v_skill(h, sid, l, key):
    key = MODEL if key == 'AVKF' else key
    return 100 * (float(M[(sid, h, f'{key}-{l}')]['RMSE']) / float(M[(sid, h, l)]['RMSE']) - 1)
cols = [('HarmReg', 'HarmReg', 0.0), ('AVKF', 'AVKF', 1.0), ('EMD', 'EMD', 2.4), ('VMD', 'VMD', 3.4), ('VKF', 'VKF', 4.4)]
groups = [('Causal', 0.0, 2.0), ('Windowed', 2.4, 5.4)]
draw_grid(f'{PFX}Fig04_skill_heatmap', cols, groups, v_skill, lambda v, *a: fmt_signed(v),
          TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12),
          'RMSE change vs. the same learner on raw lags (%).  Blue = lower error, red = higher error.\nBoxed cell = lowest-error method in that row (no box: raw lags are best)',
          best_rule=True, cbar_ticks=[-10, -5, 0, 5, 10])

# ---- DM significance heatmap (one family of 270 tests)
D = dmtable('ana')
def v_dm(h, sid, l, key):
    return float(D[(h, sid, l, key)]['DM'])
def t_dm(v, h, sid, l, key):
    r = D[(h, sid, l, key)]
    if float(r['p_Holm_global']) < 0.05: return fmt_signed(v) + '‡'
    if float(r['q_BH_global']) < 0.05: return fmt_signed(v) + '†'
    return ''
cols2 = [('Raw', 'Raw', 0.0), ('HarmReg', 'HarmReg', 1.0), ('AVKF-SS', 'SS', 2.0), ('EMD', 'EMD', 3.4), ('VMD', 'VMD', 4.4), ('VKF', 'VKF', 5.4)]
groups2 = [('Raw / causal', 0.0, 3.0), ('Windowed', 3.4, 6.4)]
draw_grid(f'{PFX}Fig05_dm_significance', cols2, groups2, v_dm, t_dm,
          TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5),
          'Diebold–Mariano statistic of AVKF vs. the column reference (same learner; SS = state-space forecast alone).\nBlue = AVKF better, red = worse.  '
          'Numbers only where significant after correction over all 270 tests:  † BH-FDR q < 0.05,  ‡ Holm p < 0.05',
          fs=5.6, dark_thr=3.2, cbar_ticks=[-4, -2, 0, 2, 4])
n = len(D); bh_w = sum(1 for r in D.values() if float(r['q_BH_global']) < 0.05 and float(r['DM']) < 0); bh_l = sum(1 for r in D.values() if float(r['q_BH_global']) < 0.05 and float(r['DM']) > 0)
print('family', n, 'BH better/worse', bh_w, bh_l)
