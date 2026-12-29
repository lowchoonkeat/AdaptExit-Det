"""Figure 3 of the paper (fine validation grids of the agreement controller, five seeds) in a print-friendly layout:
2 x 3 panels spanning two columns, one shared color scale (synthesized validation latency of feasible grid points, ms),
infeasible points in gray, own-seed choice marked by a star.
Reads results/ and writes results/figures/fig_threshold_heatmap_fine.pdf and .png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'
SEEDS = [42, 123, 456, 789, 1024]
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'font.family': 'serif'})
grids = {}
for s in SEEDS:
    g = pd.read_csv(R / f'val_grid_agreement_seed{s}.csv')
    grids[s] = g[g.grid == 'fine']
lat_all = np.concatenate([g[g.feasible.astype(bool)].latency_ms.values for g in grids.values()])
vmin, vmax = float(lat_all.min()), float(lat_all.max())
fig, axs = plt.subplots(2, 3, figsize=(7.16, 5.0), constrained_layout=True)
cmap = plt.get_cmap('viridis').copy()
cmap.set_bad('#cfcfcf')
im = None
for ax, s in zip(axs.flat, SEEDS):
    g = grids[s]
    t3s, t4s = sorted(g.tau_p3.unique()), sorted(g.tau_p4.unique())
    M = np.array([[g[(g.tau_p3 == a) & (g.tau_p4 == b)].latency_ms.iloc[0] for b in t4s] for a in t3s])
    F = np.array([[bool(g[(g.tau_p3 == a) & (g.tau_p4 == b)].feasible.iloc[0]) for b in t4s] for a in t3s])
    im = ax.imshow(np.ma.masked_where(~F, M), cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto', origin='lower')
    so = json.load(open(R / f'select_seed{s}.json'))['agreement']['own']
    ix = t4s.index(min(t4s, key=lambda v: abs(v - so['tau_p4'])))
    iy = t3s.index(min(t3s, key=lambda v: abs(v - so['tau_p3'])))
    ax.plot(ix, iy, marker='*', color='red', mec='white', mew=0.6, ms=13)
    ttl = f'seed {s}'
    if so.get('fallback_no_feasible_point'):
        ttl += ' (fallback)'
    ax.set_title(ttl, fontsize=9)
    ax.set_xticks(range(0, len(t4s), 3), [f'{t4s[i]:g}' for i in range(0, len(t4s), 3)])
    ax.set_yticks(range(0, len(t3s), 3), [f'{t3s[i]:g}' for i in range(0, len(t3s), 3)])
    ax.set_xlabel(r'$\tau_{\mathrm{P4}}$')
    ax.set_ylabel(r'$\tau_{\mathrm{P3}}$')
ax = axs.flat[5]
ax.axis('off')
cb = fig.colorbar(im, ax=ax, location='left', fraction=0.5, shrink=0.9, pad=0.0)
cb.set_label('synthesized validation latency (ms)', fontsize=8)
cb.ax.tick_params(labelsize=8)
ax.text(0.55, 0.5, 'gray: infeasible\n(early-exit share outside\n5-95% or drop > 1.0 pt)\n\nred star: own-seed\nchoice', transform=ax.transAxes,
        va='center', ha='left', fontsize=8)
for ext in ('pdf', 'png'):
    fig.savefig(R / 'figures' / f'fig_threshold_heatmap_fine.{ext}', dpi=200)
print('ok', vmin, vmax)
