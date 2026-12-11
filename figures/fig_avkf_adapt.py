import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
import matplotlib.dates as mdates

Z = np.load(TB / 'avkf_adapt.npz', allow_pickle=True)
ALL = [('01554000', 'Susquehanna'), ('06191500', 'Yellowstone'), ('13317000', 'Salmon'), ('06934500', 'Missouri'),
       ('02177000', 'Chattooga'), ('01646500', 'Potomac'), ('03451500', 'French Broad'), ('12134500', 'Skykomish')]
fig = plt.figure(figsize=(6.9, 7.6), constrained_layout=True)
gs = fig.add_gridspec(6, 4, height_ratios=[0.12, 1.0, 1.0, 1.25, 0.95, 0.95])
axt = fig.add_subplot(gs[0, :]); axt.axis('off')
axt.text(0, 0.1, '(a)  Annual harmonic amplitude of the filter, % of its end-of-training value. Shaded: test period. Text: median year-to-year change',
         transform=axt.transAxes, ha='left', va='bottom', fontsize=7.4, color=INK)
axs = []
for i, (sid, nm) in enumerate(ALL):
    ax = fig.add_subplot(gs[1 + i // 4, i % 4], sharey=axs[0] if axs else None); axs.append(ax)
    d = Z[f'{sid}_dates'].astype('datetime64[D]'); a = Z[f'{sid}_amp_pct']; meta = Z[f'{sid}_meta']
    ax.axvspan(np.datetime64(meta[1]), np.datetime64(meta[2]), color='#efeee9', zorder=0)
    ax.axhline(100, color=GRAY3, lw=0.8, zorder=1)
    ax.plot(d, a, color=BLUE, lw=1.0, zorder=3)
    ax.text(0.04, 0.95, nm, transform=ax.transAxes, ha='left', va='top', fontsize=6.8, fontweight='bold', color=INK)
    ax.text(0.96, 0.05, f"{float(Z[f'{sid}_yoy']):.1f} %/yr", transform=ax.transAxes, ha='right', va='bottom', fontsize=6.2, color=INK2)
    ax.xaxis.set_major_locator(mdates.YearLocator(10)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.grid(axis='x', visible=False); ax.tick_params(axis='x', labelsize=6.0)
    if i % 4: plt.setp(ax.get_yticklabels(), visible=False)
    else: ax.set_ylabel('% of end of training', fontsize=6.6)
    if i < 4: plt.setp(ax.get_xticklabels(), visible=False)
axs[0].set_ylim(50, 200); axs[0].set_yticks([50, 100, 150, 200])

def two_year(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10))); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.grid(axis='x', visible=False)

ds = Z['01554000_d2'].astype('datetime64[D]'); ys = Z['01554000_y2']; cs = Z['01554000_comps2']
ax = fig.add_subplot(gs[3, :])
ax.plot(ds, ys, color=GRAY2, lw=0.8, label='Observed ln Q')
ax.plot(ds, cs[:, 0], color=BLUE, lw=1.1, label='Level $l_t$')
ax.set_ylabel('ln Q', fontsize=7)
ax.set_title('(b)  Susquehanna at Sunbury: observed ln Q and the filtered level', loc='left', fontsize=7.4)
ax.legend(loc='upper right', ncol=2, fontsize=6.4, handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)
two_year(ax); plt.setp(ax.get_xticklabels(), visible=False)
ax2 = fig.add_subplot(gs[4, :], sharex=ax)
ax2.axhline(0, color=GRAY3, lw=0.8, zorder=1)
ax2.plot(ds, cs[:, 1], color=ORANGE, lw=1.1, label='Annual harmonic')
ax2.plot(ds, cs[:, 2], color=AQUA, lw=1.1, label='Semi-annual harmonic')
ax2.set_ylabel('ln Q', fontsize=7)
ax2.set_title('(c)  Susquehanna at Sunbury: seasonal components (level + harmonics = observed ln Q)', loc='left', fontsize=7.4)
ax2.legend(loc='upper right', ncol=2, fontsize=6.4, handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)
two_year(ax2); plt.setp(ax2.get_xticklabels(), visible=False)
dc = Z['02177000_d2'].astype('datetime64[D]'); cc = Z['02177000_comps2']
ax3 = fig.add_subplot(gs[5, :], sharex=ax)
ax3.axhline(0, color=GRAY3, lw=0.8, zorder=1)
ax3.plot(dc, cc[:, 3], color=BLUE, lw=0.8)
ax3.set_ylabel('ln Q', fontsize=7)
ax3.set_title('(d)  Chattooga: autoregressive residual $u_t$ (non-zero only in the three flashy catchments)', loc='left', fontsize=7.4)
two_year(ax3)
save(fig, f'{PFX}Fig03_adaptation')
