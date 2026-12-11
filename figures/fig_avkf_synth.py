import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
import json
D = TB / 'sentetik'
T = {r['scenario']: r for r in load_csv(D / 'tablo_sentetik_avkf.csv')}
V = {r['scenario']: r for r in load_csv(D / 'tablo_sentetik_vkf2.csv')}
X = json.load(open(D / 'synth_extra.json'))
Z = np.load(D / 'sentetik_avkf_izler.npz')
SC = [('S1_constant', 'S1  constant'), ('S2_drifting_amp', 'S2  amplitude drift'), ('S3_abrupt_shift', 'S3  abrupt shift'),
      ('S4_asymmetric_snow', 'S4  snowmelt pulse'), ('S5_drifting_phase', 'S5  timing drift')]
def val(s, m):
    if m == 'AVKF': return float(T[s]['AVKF_seas_mean']), float(T[s]['AVKF_seas_sd'])
    if m == 'VMD': return float(T[s]['VMD_seas_mean']), float(T[s]['VMD_seas_sd'])
    if m == 'EMD': return float(T[s]['EMD_blind_seas_mean']), float(T[s]['EMD_blind_seas_sd'])
    if m == 'VKF': return float(V[s]['VKF2_narrow_mean']), float(V[s]['VKF2_narrow_sd'])
    return tuple(X[s][m])
M = [('AVKF', 'AVKF (causal filter)'), ('Static_HR', 'Harmonic regression, fixed'), ('Rolling_HR_3y', 'Harmonic regression, 3-year window'),
     ('RLS_HR', 'Harmonic regression, recursive'), ('VMD', 'Windowed VMD'), ('EMD', 'Windowed EMD'), ('VKF', 'Windowed VKF')]
fig = plt.figure(figsize=(6.9, 4.9), constrained_layout=True)
gs = fig.add_gridspec(2, 15, height_ratios=[1.25, 1.0])
ax0 = None
for i, (s, lab) in enumerate(SC):
    ax = fig.add_subplot(gs[0, 3 * i: 3 * i + 3], sharey=ax0, sharex=ax0); ax0 = ax0 or ax
    zero = X[s]['Zero'][0]
    ax.axvline(zero, color=GRAY2, lw=0.9, ls=(0, (3, 2)), zorder=1)
    for j, (m, ml) in enumerate(M):
        mu, sd = val(s, m); yy = len(M) - 1 - j
        col = BLUE if m == 'AVKF' else GRAY1
        ax.plot([mu - sd, mu + sd], [yy, yy], color=col, lw=1.4, alpha=0.55, zorder=2, solid_capstyle='round')
        ax.plot([mu], [yy], marker='o', ms=5.0, mfc=col, mec='white', mew=0.8, ls='none', zorder=3)
    ax.set_title(lab, loc='left', fontsize=6.6, fontweight='bold', pad=4)
    ax.set_xlim(0, 0.72); ax.set_xticks([0, 0.3, 0.6]); ax.set_ylim(-0.6, len(M) - 0.4)
    ax.grid(axis='y', visible=False)
    if i == 0:
        ax.set_yticks(range(len(M))); ax.set_yticklabels([ml for _, ml in M][::-1], fontsize=6.8)
        ax.get_yticklabels()[-1].set_fontweight('bold')
    else:
        ax.tick_params(axis='y', left=False, labelleft=False)
    if i == 2: ax.set_xlabel('RMSE of the seasonal component at the forecast origin (ln units)', fontsize=6.8)
    if i == 4: ax.text(zero - 0.02, len(M) - 0.62, 'no estimate', fontsize=5.8, color=GRAY1, ha='right', va='center')
for i, (s, lab) in enumerate([('S2_drifting_amp', 'S2  amplitude drift'), ('S3_abrupt_shift', 'S3  abrupt shift'), ('S5_drifting_phase', 'S5  timing drift')]):
    ax = fig.add_subplot(gs[1, 5 * i: 5 * i + 5])
    o = Z[f'{s}_origins'] / 365.25
    ax.plot(o, Z[f'{s}_true'], color=GRAY1, lw=1.0, marker='o', ms=2.6, mfc=GRAY1, mec='none', label='True seasonal component', zorder=2)
    ax.plot(o, Z[f'{s}_avkf'], color=BLUE, lw=1.2, marker='o', ms=2.6, mfc=BLUE, mec='none', label='AVKF estimate', zorder=3)
    if s == 'S3_abrupt_shift':
        ax.axvline(6900 / 365.25, color=GRAY2, lw=0.8, ls=(0, (3, 2))); ax.text(6900 / 365.25 + 0.2, 1.52, 'shift', fontsize=6.0, color=GRAY1, va='top')
    ax.set_title(lab, loc='left', fontsize=7.0, fontweight='bold', pad=4)
    ax.set_ylim(-1.6, 1.6); ax.set_xlabel('Year of the synthetic series', fontsize=6.8)
    if i == 0: ax.set_ylabel('ln units', fontsize=6.8); ax.legend(loc='lower left', fontsize=6.0, ncol=1, handlelength=1.6, borderaxespad=0.3)
    else: ax.tick_params(axis='y', labelleft=False)
    ax.grid(axis='x', visible=False)
save(fig, f'{PFX}Fig_synthetic')
