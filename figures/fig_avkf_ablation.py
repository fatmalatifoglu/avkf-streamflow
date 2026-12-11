import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
from matplotlib.lines import Line2D

R = load_csv(TB / 'tablo_avkf_ablasyon.csv')
order = []
for r in R:
    if r['kind'] != 'full' and (r['kind'], r['variant'], r['label']) not in order:
        order.append((r['kind'], r['variant'], r['label']))
order = [o for o in order if o[0] == 'ref'] + [o for o in order if o[0] == 'abl']
rows = [(lab, np.array([float(r['pct_vs_full']) for r in R if r['variant'] == v]), kind) for kind, v, lab in order]

fig, ax = plt.subplots(figsize=(6.9, 4.5), constrained_layout=True)
n = len(rows)
for i, (lab, vals, kind) in enumerate(rows):
    jit = (np.arange(vals.size) % 5 - 2) * 0.075
    ax.plot(vals, np.full(vals.size, i) + jit, ls='none', marker='o', ms=3.1, mfc=GRAY3, mec='white', mew=0.4, zorder=3)
    col = ORANGE if kind == 'ref' else BLUE
    med = float(np.median(vals))
    ax.plot([med], [i], marker='D', ms=5.6, mfc=col, mec='white', mew=0.8, ls='none', zorder=5)
    ax.text(1.012, i, fmt_signed(med, 2), transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.6, color=INK2)
ax.axvline(0, color=INK, lw=0.9, zorder=2)
ax.axhline(1.5, color=GRID, lw=0.8, zorder=1)
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.set_ylim(n - 0.5, -0.6)
ax.tick_params(axis='y', length=0); ax.grid(axis='y', visible=False)
lo, hi = min(r[1].min() for r in rows), max(r[1].max() for r in rows)
XC = 30.0
if hi > XC:
    for i, (lab, vals, kind) in enumerate(rows):
        k = int((vals > XC).sum())
        if k:
            ax.text(XC, i - 0.33, f'{k} beyond scale (max {fmt_signed(vals.max(), 0)})', ha='right', va='center', fontsize=5.6, color=INK2)
    hi = XC
ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.02 * (hi - lo))
ax.set_xlabel('RMSE change relative to the full AVKF input (%); positive = higher error.  Same ANN learner.\nRight-hand numbers: median over the 15 cases', fontsize=6.8)
ax.set_title('Which inputs of the AVKF model matter?  Five stations × three lead times', loc='left', fontsize=8.0)
ax.text(1.012, 1.0, 'Median', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.2, color=INK2)
handles = [Line2D([0], [0], marker='o', ls='none', ms=3.8, mfc=GRAY3, mec='white', mew=0.4, label='One station and lead time'),
           Line2D([0], [0], marker='D', ls='none', ms=5.2, mfc=BLUE, mec='white', mew=0.7, label='Median of ablation'),
           Line2D([0], [0], marker='D', ls='none', ms=5.2, mfc=ORANGE, mec='white', mew=0.7, label='Median of no-filter reference')]
fig.legend(handles=handles, loc='outside lower center', ncol=3, fontsize=6.4, handletextpad=0.4, columnspacing=1.6)
save(fig, f'{PFX}Fig13_ablation')
