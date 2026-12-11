import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz import *
from matplotlib.patches import Rectangle

HORIZ = (1, 3, 7)
REGIME_SHORT = {'01554000': 'mixed', '06191500': 'snowmelt', '13317000': 'snowmelt',
                '06934500': 'regulated', '02177000': 'rain-driven'}

def draw_grid(name, cols, groups, value, text, norm, cbar_label, title_note=None,
              best_rule=False, fs=5.9, dark_thr=7.5, cbar_ticks=None, extend='both', figsize=(6.9, 6.0)):
    """cols: list of (key, label, x0); groups: list of (label, xa, xb) header rules.
    value(h, sid, learner, key) -> float | None ; text(v, h, sid, learner, key) -> str ('' = none)."""
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[0.50, 1, 1, 1])
    ax_lab = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[0, j + 1], sharey=ax_lab) for j in range(3)]
    gap_rows = 0.5
    ymax = len(STATIONS) * 3 + (len(STATIONS) - 1) * gap_rows
    xmax = max(c[2] for c in cols) + 1.0
    cmap = DIV
    for j, h in enumerate(HORIZ):
        ax = axes[j]
        for si, (sid, *_r) in enumerate(STATIONS):
            for li, l in enumerate(LEARNERS):
                y0 = si * (3 + gap_rows) + li
                vals = []
                for key, lab, x0 in cols:
                    v = value(h, sid, l, key)
                    if v is None: continue
                    vals.append((v, x0))
                    ax.add_patch(Rectangle((x0, y0), 1, 1, fc=cmap(norm(v)), ec=SURF, lw=0.8, zorder=2))
                    t = text(v, h, sid, l, key)
                    if t:
                        ax.text(x0 + 0.5, y0 + 0.52, t, ha='center', va='center', fontsize=fs,
                                color='white' if abs(v) > dark_thr else INK, zorder=6)
                if best_rule and vals:
                    b = min(vals)
                    if b[0] < 0:
                        ax.add_patch(Rectangle((b[1] + 0.04, y0 + 0.04), 0.92, 0.92, fill=False, ec=INK, lw=0.9, zorder=7))
        ax.set_xlim(-0.05, xmax + 0.05); ax.set_ylim(ymax + 0.05, -0.05)
        ax.set_xticks([c[2] + 0.5 for c in cols]); ax.set_xticklabels([c[1] for c in cols], fontsize=5.5)
        ax.xaxis.tick_top(); ax.tick_params(axis='x', length=0, pad=2)
        ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        if j == 0:
            ax.set_yticks([si * (3 + gap_rows) + li + 0.5 for si in range(len(STATIONS)) for li in range(3)])
            ax.set_yticklabels([l for _ in STATIONS for l in LEARNERS], fontsize=6.2)
            ax.tick_params(axis='y', length=0, pad=2)
        else:
            ax.tick_params(axis='y', left=False, labelleft=False)
        ax.set_title(f'({chr(97 + j)})  h = {h} d', loc='left', pad=27, fontsize=8.4, color=INK)
        for lab, xa, xb in groups:
            ax.annotate('', xy=(xa, 1.0), xytext=(xb, 1.0), xycoords=('data', 'axes fraction'),
                        textcoords=('data', 'axes fraction'), annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', lw=0.7, color=AXIS, shrinkA=0, shrinkB=0),
                        xytext_offset=None) if False else None
            ax.plot([xa, xb], [1.0, 1.0], transform=ax.get_xaxis_transform(), color=AXIS, lw=0.7,
                    clip_on=False, solid_capstyle='butt', zorder=1)
            ax.text((xa + xb) / 2, 1.0, '', transform=ax.get_xaxis_transform())
            ax.annotate(lab, xy=((xa + xb) / 2, 1.0), xycoords=('data', 'axes fraction'),
                        xytext=(0, 13), textcoords='offset points', ha='center', va='bottom',
                        fontsize=6.2, color=INK2, annotation_clip=False)
    # station labels in the left axes
    ax_lab.set_xlim(0, 1); ax_lab.axis('off')
    for si, (sid, nm, loc, reg) in enumerate(STATIONS):
        yc = si * (3 + gap_rows) + 1.5
        ax_lab.text(1.0, yc - 0.18, nm, ha='right', va='center', fontsize=7.0, fontweight='bold', color=INK)
        ax_lab.text(1.0, yc + 0.34, REGIME_SHORT[sid], ha='right', va='center', fontsize=5.8, color=INK2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation='horizontal',
                      fraction=0.03, pad=0.02, aspect=40, shrink=0.78, extend=extend)
    cb.set_label(cbar_label, fontsize=6.6, color=INK2)
    if cbar_ticks is not None: cb.set_ticks(cbar_ticks)
    cb.outline.set_visible(False); cb.ax.tick_params(length=2, labelsize=6.2)
    save(fig, name)
    return fig
