import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avkf_veri import *
from matplotlib.lines import Line2D

rng = np.random.default_rng(11)
MODELS = [('Persistence', 'Persistence', GRAY2, 'o'),
          ('ANN', 'Raw lags (ANN)', ORANGE, 's'),
          (f'{MODEL}-ANN', 'AVKF (ANN)', BLUE, '^'),
          ('AVKF-SS', 'AVKF-SS (state space only)', AQUA, 'D')]
BLOCK, B = 45, 4000

def n_events(flag, gap=7):
    idx = np.flatnonzero(flag)
    return 0 if idx.size == 0 else 1 + int(np.sum(np.diff(idx) >= gap))

def boot(ohi, phi):
    n = ohi.size; nb = n // BLOCK
    o = ohi[:nb*BLOCK].reshape(nb, BLOCK); p = phi[:nb*BLOCK].reshape(nb, BLOCK)
    hit = (o & p).sum(1); miss = (o & ~p).sum(1); fa = (~o & p).sum(1)
    idx = rng.integers(0, nb, (B, nb))
    H, Mi, F = hit[idx].sum(1), miss[idx].sum(1), fa[idx].sum(1)
    pod = H / np.maximum(H + Mi, 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        sr = np.where(H + F > 0, H / (H + F), np.nan)
    q = lambda a: tuple(np.nanpercentile(a, [2.5, 97.5])) if np.isfinite(a).sum() > 50 else (np.nan, np.nan)
    return q(pod), q(sr)

def get_stats(h):
    out = {}
    for sid, nm, *_ in STATIONS:
        z = np.load(TB / 'ana' / f'tahmin_{sid}.npz', allow_pickle=True)
        obs = z[f'obs_h{h}']; thr = np.quantile(obs, 0.95); ohi = obs >= thr
        ev = n_events(ohi)
        for key, lab, col, mk in MODELS:
            phi = z[f'pred_h{h}_{key}'] >= thr
            hit, miss, fa = (int((ohi & phi).sum()), int((ohi & ~phi).sum()), int((~ohi & phi).sum()))
            pod = hit / max(hit + miss, 1); sr = hit / (hit + fa) if (hit + fa) > 0 else np.nan
            ci_p, ci_s = boot(ohi, phi)
            out[(sid, key)] = dict(pod=pod, sr=sr, ci_p=ci_p, ci_s=ci_s, ev=ev, csi=hit / max(hit + miss + fa, 1))
    return out

def perf_axes(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.grid(False)
    sr = np.linspace(0.005, 1, 400)
    for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        den = 1 / c + 1 - 1 / sr
        pod = np.where(den > 0, 1 / den, np.nan)
        ok = (pod <= 1) & (pod >= 0)
        ax.plot(sr[ok], pod[ok], color='#d6d5cd', lw=0.7, zorder=1)
    for c in (0.2, 0.4, 0.6, 0.8):
        ax.text(1.015, c, f'{c:.1f}', ha='left', va='center', fontsize=5.3, color=MUTED, clip_on=False)
    ax.text(1.015, 1.0, 'CSI', ha='left', va='center', fontsize=5.3, color=MUTED, clip_on=False)
    ax.plot([0, 1], [0, 1], color='#c9c8c0', lw=1.0, zorder=1.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0', '', '0.5', '', '1']); ax.set_yticklabels(['0', '', '0.5', '', '1'])

def fig_perf(h, name):
    st = get_stats(h)
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.9), constrained_layout=True)
    axes = axes.ravel()
    for i, (sid, nm, loc, reg) in enumerate(STATIONS):
        ax = axes[i]; perf_axes(ax)
        for key, lab, col, mk in MODELS:
            d = st[(sid, key)]
            x, y = d['sr'], d['pod']
            if np.isnan(x):
                ax.plot([0.0], [y], marker=mk, ms=5.2, mfc='white', mec=col, mew=1.1, ls='none', zorder=4, clip_on=False)
                continue
            if np.isfinite(d['ci_s'][0]):
                ax.plot(d['ci_s'], [y, y], color=col, lw=0.9, alpha=0.55, zorder=3, solid_capstyle='butt')
            if np.isfinite(d['ci_p'][0]):
                ax.plot([x, x], d['ci_p'], color=col, lw=0.9, alpha=0.55, zorder=3, solid_capstyle='butt')
            ax.plot([x], [y], marker=mk, ms=5.4, mfc=col, mec='white', mew=0.9, ls='none', zorder=5)
        ax.set_title(f"({chr(97 + i)}) {nm}", loc='left', fontsize=8.0, fontweight='bold', pad=6)
        ax.text(1.0, 1.015, f"{st[(sid, 'ANN')]['ev']} independent events", transform=ax.transAxes, ha='right', va='bottom',
                fontsize=5.8, color=INK2, clip_on=False)
        if i in (0, 3): ax.set_ylabel('Probability of detection (POD)', fontsize=6.4)
        if i >= 2: ax.set_xlabel('Success ratio (1 − FAR)', fontsize=6.4)
    axl = axes[5]; axl.axis('off')
    handles = [Line2D([0], [0], marker=mk, ls='none', ms=5.6, mfc=col, mec='white', mew=0.8, label=lab) for key, lab, col, mk in MODELS]
    leg = axl.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=6.8, handletextpad=0.5, labelspacing=0.65,
                     title=f'Forecast lead time: {h} days', title_fontsize=7.0, alignment='left')
    leg.get_title().set_color(INK)
    axl.text(0.0, 0.50,
             f"Flood = observed Q ≥ test-period Q95.\nUpper right is better; thin grey curves are\nCSI isolines, the diagonal is unbiased\nfrequency.  Bars: 95% block-bootstrap\nintervals ({BLOCK}-day blocks).\nOpen marker: no alarm issued.",
             transform=axl.transAxes, ha='left', va='top', fontsize=6.0, color=INK2, linespacing=1.35)
    save(fig, name)

if __name__ == '__main__':
    fig_perf(7, f'{PFX}Fig06_flood_performance_h7')
    fig_perf(3, f'{PFX}Fig06b_flood_performance_h3')
