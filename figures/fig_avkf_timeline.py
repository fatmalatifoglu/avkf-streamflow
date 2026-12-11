import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz import *
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

TINT_B, TINT_O, TINT_A, TINT_G = '#dbe8f8', '#fbe0d4', '#d4efe5', '#efeee9'
fig = plt.figure(figsize=(6.9, 4.5))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 66)

def bar(x0, x1, y, h, fc, ec=None, lw=0.0, hatch=None):
    p = Rectangle((x0, y), x1 - x0, h, fc=fc, ec=ec if ec else 'none', lw=lw, hatch=hatch, zorder=2)
    ax.add_patch(p); return p
def txt(x, y, s, **kw):
    kw.setdefault('fontsize', 6.6); kw.setdefault('color', INK); kw.setdefault('va', 'center'); kw.setdefault('ha', 'center')
    return ax.text(x, y, s, zorder=6, **kw)

# ---------------- (a) chronological partition
txt(1, 64, '(a)  Chronological partition at each station (no shuffling)', ha='left', fontsize=8.0, fontweight='bold')
y0, h0 = 52, 6.2
bar(1, 62, y0, h0, TINT_B); bar(62, 74, y0, h0, TINT_O); bar(74, 99, y0, h0, TINT_A)
for x in (62, 74):
    ax.plot([x, x], [y0, y0 + h0], color=SURF, lw=1.6, zorder=3)
txt(31.5, y0 + h0 / 2, 'Training', fontweight='bold'); txt(68, y0 + h0 / 2, 'Validation', fontweight='bold', fontsize=6.4)
txt(86.5, y0 + h0 / 2, 'Test (10 y)', fontweight='bold')
txt(31.5, y0 - 2.6, 'filter calibration, harmonic OLS, learner fit', color=INK2, fontsize=6.2)
txt(68, y0 - 2.6, '3 y: tuning only', color=INK2, fontsize=6.2)
txt(86.5, y0 - 2.6, 'out-of-sample scoring', color=INK2, fontsize=6.2)
arr = FancyArrowPatch((1, y0 + h0 + 2.4), (99, y0 + h0 + 2.4), arrowstyle='-|>', mutation_scale=7, lw=0.8, color=MUTED, zorder=2)
ax.add_patch(arr); txt(99, y0 + h0 + 4.4, 'time', ha='right', color=MUTED, fontsize=6.2)

# ---------------- (b) information at one forecast origin
txt(1, 41.0, r'(b)  Information available at one forecast origin  $t$', ha='left', fontsize=8.0, fontweight='bold')
xt = 62.0
# rows
r1, r2, r3 = 31.0, 22.5, 14.0; rh = 5.4
txt(1, r1 + rh / 2, 'Windowed EMD, VMD, VKF', ha='left', fontsize=6.6, color=INK2)
txt(1, r2 + rh / 2, 'AVKF (proposed)', ha='left', fontsize=6.6, color=INK2, fontweight='bold')
txt(1, r3 + rh / 2, r'Learner inputs at  $t$', ha='left', fontsize=6.6, color=INK2)
bx0 = 22.5
bar(bx0, xt, r1, rh, TINT_O)
txt((bx0 + xt) / 2, r1 + rh / 2, r'window  $W$ = 1,096 d, re-decomposed at every origin', fontsize=6.3)
bar(bx0, xt, r2, rh, TINT_B)
txt((bx0 + xt) / 2, r2 + rh / 2, r'one causal pass: state at  $t$  uses  $y_1,\ldots,y_t$  only', fontsize=6.3)
# lag markers
lag_x = [xt - 0.6, xt - 2.3, xt - 4.0, xt - 9.2, xt - 17.0]
for lx in lag_x:
    ax.plot([lx], [r3 + rh / 2], marker='o', ms=4.2, mfc=INK2, mec='white', mew=0.7, zorder=5, ls='none')
ax.plot([lag_x[-1] - 1.5, xt], [r3 + rh / 2, r3 + rh / 2], color=GRID, lw=0.8, zorder=1)
txt(bx0, r3 + rh / 2, 'lags 1, 2, 3, 7, 14 d\nsin/cos DOY, state-space forecast', ha='left', fontsize=6.0, color=INK2, linespacing=1.3)
# future region
bar(xt, 99, 13.0, 27.0, TINT_G, hatch='////', ec='#d8d7cf', lw=0.0)
txt(80.5, 36.2, r'Unseen at origin  $t$', fontweight='bold', fontsize=6.6, color=INK, bbox=dict(fc=SURF, ec='none', pad=1.4))
txt(80.5, 32.9, r'$y_{t+1},\ldots,y_{t+h}$', fontsize=6.3, color=INK2, bbox=dict(fc=SURF, ec='none', pad=1.0))
# origin line (solid) and label above rows
ax.plot([xt, xt], [12.0, 40.0], color=INK, lw=1.1, zorder=7)
txt(xt, 40.6, '', fontsize=6)
# forecast arrow and target
ty = r3 + rh / 2
ax.add_patch(FancyArrowPatch((xt + 0.8, ty), (89.0, ty), arrowstyle='-|>', mutation_scale=8, lw=1.0, color=BLUE, zorder=8))
ax.plot([91.0], [ty], marker='*', ms=9, mfc=BLUE, mec='white', mew=0.6, zorder=9, ls='none')
txt(74.5, ty + 3.4, r'forecast  $\hat{y}_{t+h|t}$', color=BLUE, fontsize=6.4, fontweight='bold')
txt(92.0, ty + 3.6, r'target $y_{t+h}$', fontsize=6.2, color=INK)
# time axis
ay = 8.4
ax.add_patch(FancyArrowPatch((1, ay), (99, ay), arrowstyle='-|>', mutation_scale=7, lw=0.8, color=MUTED, zorder=2))
ax.plot([xt, xt], [ay - 1.0, ay + 1.0], color=INK, lw=1.1, zorder=3)
txt(xt, ay - 2.8, r'origin  $t$', fontsize=6.4)
txt(24, ay + 2.4, 'past: observed, allowed', color=INK2, fontsize=6.2)
txt(81, ay + 2.4, 'future: never used', color=INK2, fontsize=6.2)
# evaluation strip
p = FancyBboxPatch((1, 0.4), 98, 4.2, boxstyle='round,pad=0.0,rounding_size=0.8', fc='#f3f2ee', ec='none', zorder=2); ax.add_patch(p)
txt(50, 2.5, 'Scored in discharge units (m³/s): RMSE, NSE, KGE, flood POD/FAR/CSI;  Diebold–Mariano tests with BH-FDR and Holm correction', fontsize=6.0, color=INK2)
save(fig, 'Fig01_protocol_timeline')
