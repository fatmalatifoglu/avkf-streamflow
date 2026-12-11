import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
from matplotlib.lines import Line2D

SETS = [('2016–2026, five stations', 'ana', BLUE), ('2006–2016, same five stations', 'kaydir', ORANGE), ('2016–2026, three new catchments', 'yeni', AQUA)]
REFS = [('Raw lags', '{L}'), ('Harmonic regression', 'HarmReg-{L}'), ('Windowed VKF (fast, tuned)', 'VKF-{L}'),
        ('Windowed EMD', 'EMD-{L}'), ('Windowed VMD', 'VMD-{L}')]

def cases(tag, ref):
    R = {k: float(r['RMSE']) for k, r in mtable(tag).items()}
    sites = sorted({k[0] for k in R})
    return [100 * (R[(s, h, f'{MODEL}-{L}')] / R[(s, h, ref.format(L=L))] - 1) for s in sites for h in (1, 3, 7) for L in LEARNERS]

fig, ax = plt.subplots(figsize=(6.9, 3.9), constrained_layout=True)
n = len(REFS); offs = (-0.24, 0.0, 0.24); stats = {}
for i, (rl, ref) in enumerate(REFS):
    for j, (sl, tag, col) in enumerate(SETS):
        v = np.array(cases(tag, ref))
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        y = i + offs[j]
        ax.plot([q1, q3], [y, y], color=col, lw=1.6, solid_capstyle='butt', zorder=3)
        ax.plot([med], [y], marker='o', ms=5.4, mfc=col, mec='white', mew=0.8, ls='none', zorder=5)
        ax.text(1.012, y, f'{int((v < 0).sum())}/{v.size}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.3, color=INK2)
        stats[(rl, sl)] = (q1, med, q3, int((v < 0).sum()), v.size)
ax.axvline(0, color=INK, lw=0.9, zorder=2)
for yy in (1.5, 2.5):
    ax.axhline(yy, color=GRID, lw=0.8, zorder=1)
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in REFS]); ax.invert_yaxis(); ax.set_ylim(n - 0.5, -0.55)
ax.tick_params(axis='y', length=0); ax.grid(axis='y', visible=False)
_lo = min(v[0] for v in stats.values()); _hi = max(v[2] for v in stats.values())
_xl0 = 2 * np.floor((min(_lo, -1.0) - 0.4) / 2); _xl1 = 2 * np.ceil((max(_hi, 1.0) + 0.4) / 2)
ax.set_xlim(_xl0, _xl1); ax.set_xticks(np.arange(_xl0, _xl1 + 0.1, 2))
ax.set_xlabel('Median RMSE change of AVKF (%) over learners (ANN, SVR, GPR), lead times (1, 3, 7 d) and stations.\nBars: interquartile range.  Negative = AVKF more accurate.', fontsize=6.6)
ax.set_title('AVKF against the alternatives on other decades and other rivers', loc='left', fontsize=8.0)
ax.text(1.012, 1.0, 'AVKF lower in', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.2, color=INK2)
handles = [Line2D([0], [0], marker='o', ls='-', lw=1.6, ms=4.8, color=c, mfc=c, mec='white', mew=0.7, label=f'{l}  (n = {len(cases(t, "{L}"))})') for l, t, c in SETS]
fig.legend(handles=handles, loc='outside lower center', ncol=3, fontsize=6.2, handletextpad=0.5, columnspacing=1.2)
save(fig, f'{PFX}Fig14_robustness')
for k, v in stats.items():
    print(f'{k[0]:30s} {k[1]:36s} q1 {v[0]:+6.2f} med {v[1]:+6.2f} q3 {v[2]:+6.2f}  lower {v[3]}/{v[4]}')
