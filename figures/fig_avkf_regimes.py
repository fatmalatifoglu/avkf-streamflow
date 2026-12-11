import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
Z = np.load(TB / 'rejim.npz', allow_pickle=True)
ALL = [('01554000', 'Susquehanna'), ('06191500', 'Yellowstone'), ('13317000', 'Salmon'), ('06934500', 'Missouri'),
       ('02177000', 'Chattooga'), ('01646500', 'Potomac'), ('03451500', 'French Broad'), ('12134500', 'Skykomish')]
fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.5), sharex=True, constrained_layout=True)
doy = np.arange(1, 366)
for i, (sid, nm) in enumerate(ALL):
    ax = axes.ravel()[i]
    q25, q50, q75 = Z[f'{sid}_q25'], Z[f'{sid}_q50'], Z[f'{sid}_q75']
    ax.fill_between(doy, q25, q75, color=BLUE, alpha=0.22, lw=0, zorder=2)
    ax.plot(doy, q50, color=BLUE, lw=1.3, zorder=3)
    ax.axhline(1.0, color=GRAY3, lw=0.7, zorder=1)
    ax.set_title(nm, loc='left', fontsize=7.4, fontweight='bold', pad=3)
    ax.set_xticks([1, 91, 182, 274]); ax.set_xticklabels(['Jan', 'Apr', 'Jul', 'Oct'])
    ax.set_ylim(0, max(2.0, float(np.ceil(q75.max() * 2) / 2)))
    ax.grid(axis='x', visible=False)
    if i % 4 == 0: ax.set_ylabel('Q / mean Q', fontsize=6.8)
save(fig, f'{PFX}Fig_regimes')
