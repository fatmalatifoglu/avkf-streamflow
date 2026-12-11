import sys, json; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz import *
from matplotlib.lines import Line2D

P = json.load(open(HERE / 'rprofile.json'))
fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.7), constrained_layout=True)
axes = axes.ravel()
SUBMITTED_FLOOR = 1e-8
tx = lambda e: r'$\mathdefault{10^{%d}}$' % e
for i, (sid, nm, loc, reg) in enumerate(STATIONS):
    ax = axes[i]; d = P[sid]
    R = np.array([p['R'] for p in d['profile']]); nll = np.array([p['nll'] for p in d['profile']])
    lo, f8, fz = d['free_floor1e-14'], d['free_floor1e-8'], d['frozen_env']
    nmin = min(nll.min(), lo['nll'], f8['nll'], fz['nll'])
    dn = nll - nmin
    ax.axvline(SUBMITTED_FLOOR, color=GRAY3, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.plot(R, dn, color=BLUE, lw=1.3, zorder=3)
    ax.plot(R, dn, marker='o', ms=3.2, mfc=BLUE, mec='white', mew=0.5, ls='none', zorder=4)
    # free optimum with the floor lowered to 1e-14 (it lands on the new floor)
    ax.plot([lo['R']], [lo['nll'] - nmin], marker='o', ms=5.4, mfc='white', mec=ORANGE, mew=1.3, ls='none', zorder=5, clip_on=False)
    ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=0.1, linscale=0.6)
    ax.set_xlim(3e-15, 0.3); ax.set_ylim(-0.02, 4e3)
    ax.set_xticks([1e-14, 1e-10, 1e-6, 1e-2]); ax.set_xticklabels([tx(-14), tx(-10), tx(-6), tx(-2)])
    ax.set_yticks([0, 0.1, 1, 10, 100, 1000]); ax.set_yticklabels(['0', '0.1', '1', '10', '100', '1000'])
    ax.minorticks_off()
    ax.set_title(f'({chr(97 + i)})  {nm}', loc='left', fontsize=8.0, fontweight='bold', pad=4)
    gap = fz['nll'] - f8['nll']
    lines = [f"frozen − free: {gap:+.3f}" if abs(gap) >= 0.0005 else "frozen − free: 0.000"]
    off = f8['nll'] - nmin
    if off > 0.5:
        lines.append(f"free fit stops {off:.1f} above\nthe best profile point")
    ax.text(0.04, 0.96, '\n'.join(lines), transform=ax.transAxes, ha='left', va='top', fontsize=6.2, color=INK2, linespacing=1.3)
    if i in (0, 3): ax.set_ylabel('Δ negative log-likelihood', fontsize=6.6)
    if i >= 2 and i != 5: ax.set_xlabel('Observation noise variance $R$', fontsize=6.6)
axl = axes[5]; axl.axis('off')
handles = [Line2D([0], [0], color=BLUE, lw=1.3, marker='o', ms=3.2, mfc=BLUE, mec='white', mew=0.5, label='Profile over fixed R'),
           Line2D([0], [0], marker='o', ls='none', ms=5.4, mfc='white', mec=ORANGE, mew=1.3, label='Free fit, floor lowered to ' + tx(-14)),
           Line2D([0], [0], color=GRAY3, lw=0.9, ls=(0, (3, 2)), label='Floor of the submitted code (' + tx(-8) + ')')]
axl.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=6.6, handletextpad=0.6, labelspacing=0.7)
axl.text(0.0, 0.52,
         "The likelihood is flat over many\norders of magnitude of R and only\nrejects R above " + tx(-4) + ".  The\noptimiser stops at whatever floor it is\ngiven, with the same likelihood.\n\n"
         "Freezing the seasonal envelope\n($q_{env}=0$) changes the likelihood by\nat most 0.07 (frozen − free, printed in\neach panel): the fitted filter is static.\n\nVertical axis: symmetric log scale.",
         transform=axl.transAxes, ha='left', va='top', fontsize=6.0, color=INK2, linespacing=1.35)
save(fig, 'Fig11_R_profile')
