import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
import json

D = TB / 'harita'
states = json.load(open(D / 'us_states_rings.json'))            # list of rings [[lon, lat], ...] (lower 48, simplified)
B = json.load(open(D / 'havza_halkalari.json'))                 # {site: {'name':..., 'gauge':[lon,lat], 'rings':[...]}}
ORDER = ['06934500', '01554000', '13317000', '01646500', '06191500', '03451500', '12134500', '02177000']
LAB = {'06934500': ('Missouri at Hermann', 8, -12, 'left'), '01554000': ('Susquehanna at Sunbury', 7, 9, 'left'), '13317000': ('Salmon at White Bird', -10, -30, 'left'),
       '01646500': ('Potomac at Little Falls', 8, -11, 'left'), '06191500': ('Yellowstone at Corwin Springs', 8, 8, 'left'), '03451500': ('French Broad at Asheville', 9, 9, 'left'),
       '12134500': ('Skykomish near Gold Bar', 9, 9, 'left'), '02177000': ('Chattooga near Clayton', 9, -11, 'left')}
fig, ax = plt.subplots(figsize=(6.9, 4.1), constrained_layout=True)
for r in states:
    r = np.asarray(r); ax.plot(r[:, 0], r[:, 1], color='#c9c8c0', lw=0.5, zorder=1)
for sid in ORDER:
    b = B[sid]
    main = sid in ('01554000', '06191500', '13317000', '06934500', '02177000')
    col = BLUE if main else ORANGE
    for r in b['rings']:
        r = np.asarray(r)
        ax.fill(r[:, 0], r[:, 1], facecolor=col, alpha=0.16 if sid == '06934500' else 0.38, edgecolor=col, lw=0.7, zorder=2 if sid == '06934500' else 3)
    gx, gy = b['gauge']
    ax.plot([gx], [gy], marker='o' if main else 's', ms=5.2, mfc=col, mec='white', mew=0.9, ls='none', zorder=6)
    lab, dx, dy, ha = LAB[sid]
    ax.annotate(lab, (gx, gy), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=6.6, color=INK, zorder=7,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))
ax.set_xlim(-125.5, -66.5); ax.set_ylim(24.0, 50.2)
ax.set_aspect(1 / np.cos(np.radians(38.0)))
ax.set_xticks([-120, -110, -100, -90, -80, -70]); ax.set_xticklabels(['120°W', '110°W', '100°W', '90°W', '80°W', '70°W'])
ax.set_yticks([25, 30, 35, 40, 45, 50]); ax.set_yticklabels(['25°N', '30°N', '35°N', '40°N', '45°N', '50°N'])
ax.grid(False)
from matplotlib.lines import Line2D
h = [Line2D([0], [0], marker='o', ls='none', ms=5.2, mfc=BLUE, mec='white', mew=0.9, label='Main set (five catchments, tested on two decades)'),
     Line2D([0], [0], marker='s', ls='none', ms=5.2, mfc=ORANGE, mec='white', mew=0.9, label='Additional catchments (three)')]
ax.legend(handles=h, loc='lower left', fontsize=6.4, handletextpad=0.4, borderaxespad=0.6)
save(fig, f'{PFX}Fig_map')
