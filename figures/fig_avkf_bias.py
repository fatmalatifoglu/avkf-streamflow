import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
from matplotlib.lines import Line2D
B = {k: float(r['Bias_peak_pct']) for k, r in mtable('ana').items()}
MODELS = [('Persistence', 'Persistence', GRAY2, 'o'), ('ANN', 'Raw lags (ANN)', ORANGE, 's'),
          (f'{MODEL}-ANN', 'AVKF (ANN)', BLUE, '^'), ('AVKF-SS', 'AVKF-SS (state space only)', AQUA, 'D')]
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=True, constrained_layout=True)
for j, h in enumerate((1, 3, 7)):
    ax = axes[j]
    for i, (sid, nm, *_r) in enumerate(STATIONS):
        vals = [B[(sid, h, k)] for k, *_ in MODELS]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=0.8, solid_capstyle='round', zorder=1)
        for (k, lab, col, mk), v, off in zip(MODELS, vals, (-0.21, -0.07, 0.07, 0.21)):
            ax.plot([v], [i + off], marker=mk, ms=5.0, mfc=col, mec='white', mew=0.8, ls='none', zorder=4)
    ax.axvline(0, color=INK2, lw=0.9, zorder=2)
    ax.set_yticks(range(len(STATIONS))); ax.set_yticklabels([s[1] for s in STATIONS])
    ax.invert_yaxis(); ax.set_ylim(len(STATIONS) - 0.5, -0.6)
    lo = min(B[(s[0], hh, k)] for s in STATIONS for hh in (1, 3, 7) for k, *_ in MODELS)
    ax.set_xlim(min(-78, 5 * np.floor(lo / 5) - 3), 8); ax.set_xticks([-75, -50, -25, 0])
    ax.set_title(f'({chr(97 + j)})  h = {h} d', loc='left', fontsize=8.2)
    ax.set_xlabel('Bias on flows ≥ Q95 (%)', fontsize=6.8)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
handles = [Line2D([0], [0], marker=mk, ls='none', ms=5.6, mfc=col, mec='white', mew=0.8, label=lab) for k, lab, col, mk in MODELS]
fig.legend(handles=handles, loc='outside lower center', ncol=4, fontsize=6.8, handletextpad=0.3, columnspacing=1.6)
save(fig, f'{PFX}Fig07_q95_bias')
