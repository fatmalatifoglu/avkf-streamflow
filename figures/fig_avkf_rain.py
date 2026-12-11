import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
R = load_csv(TB / 'yagis' / 'tablo_yagis_vaka_rmse.csv')
f = float
def chg(rows, a, b): return np.array([100 * (f(r[a]) / f(r[b]) - 1) for r in rows])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.0, 1.0]))
HZ = ['1', '3', '7']; w = 0.34
for k, (a, lab, col) in enumerate([('Raw+P', 'Precipitation added', BLUE), ('Raw+PT', 'Precipitation and temperature added', ORANGE)]):
    med = [np.median(chg([r for r in R if r['horizon'] == h], a, 'Raw')) for h in HZ]
    x = np.arange(3) + (k - 0.5) * (w + 0.03)
    ax1.bar(x, med, width=w, color=col, label=lab, zorder=3)
    for xi, m in zip(x, med): ax1.text(xi, m - 0.7, fmt_signed(m, 1), ha='center', va='top', fontsize=6.4, color=INK)
ax1.axhline(0, color=INK, lw=0.9, zorder=4)
ax1.set_xticks(range(3)); ax1.set_xticklabels(['1 day', '3 days', '7 days']); ax1.set_ylim(-31, 2)
ax1.set_ylabel('Median RMSE change vs. raw lags alone (%)', fontsize=6.8); ax1.set_xlabel('Forecast horizon', fontsize=6.8)
ax1.legend(loc='lower right', fontsize=6.3, handlelength=1.0); ax1.grid(axis='x', visible=False)
panel_title(ax1, '(a)  Adding basin meteorology to raw lags')
P = [('AVKF', 'Raw', 'Discharge only'), ('AVKF+P', 'Raw+P', 'With precipitation'), ('AVKF+PT', 'Raw+PT', 'With precipitation\nand temperature')]
for j, (a, b, lab) in enumerate(P):
    v = chg(R, a, b); yy = len(P) - 1 - j
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    ax2.plot([q1, q3], [yy, yy], color=BLUE, lw=2.0, alpha=0.5, solid_capstyle='round', zorder=2)
    ax2.plot([q2], [yy], marker='o', ms=6, mfc=BLUE, mec='white', mew=0.9, ls='none', zorder=3)
    ax2.text(13.3, yy, f'{fmt_signed(q2, 2)} %\n{int((v < 0).sum())}/{v.size} lower', fontsize=6.3, va='center', ha='left', color=INK2)
ax2.axvline(0, color=INK, lw=0.9, zorder=1)
ax2.set_yticks(range(len(P))); ax2.set_yticklabels([p[2] for p in P][::-1], fontsize=6.8); ax2.set_ylim(-0.6, len(P) - 0.4)
ax2.set_xlim(-12, 12); ax2.set_xlabel('RMSE change of AVKF inputs vs. raw lags,\nsame additional inputs (%); bar = interquartile range', fontsize=6.8)
ax2.grid(axis='y', visible=False)
panel_title(ax2, '(b)  AVKF against raw lags at equal information')
save(fig, f'{PFX}Fig_rain')
