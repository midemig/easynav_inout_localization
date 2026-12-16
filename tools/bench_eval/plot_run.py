"""plot_run.py <seq> <map> <bias> <tag> [<tag> ...]: error over time (labels shaded) and trajectories."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchlib import DATA, LEVER, Seq, rot

name, mp, bias, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
s = Seq(name)
fig, ax = plt.subplots(3, 1, figsize=(15, 16), gridspec_kw=dict(height_ratios=[1, 0.6, 2.4]))
t0 = s.scan_t[0]
for tg in tags:
    d = np.load(os.path.join(DATA, 'runs', f'{tg}_{mp}_b{bias}_{name}.npz'))
    r = d['r']
    ax[0].plot(r[:, 0] - t0, d['err'], label=tg, lw=1)
    ax[1].plot(r[:, 0] - t0, r[:, 5], lw=0.8, label=tg)
    ax[2].plot(r[:, 1], r[:, 2], lw=0.9, label=tg)
G = s.gps[s.gps[:, 6] >= 0]
gg = s.gt_at(G[:, 0])
e = np.hypot(*(G[:, 1:3] - gg[:, :2] - np.stack([rot(a) @ LEVER for a in gg[:, 2]])).T)
ax[0].plot(G[:, 0] - t0, e, 'k.', ms=2, label='GNSS error')
ax[0].plot(G[:, 0] - t0, np.sqrt(G[:, 3] + G[:, 4]), 'k:', lw=0.6, label='GNSS reported sigma')
lab = s.label
for a in ax[:2]:
    a.fill_between(s.label_t - t0, 0, 1, where=lab == 0, color='orange', alpha=0.15, transform=a.get_xaxis_transform())
    a.fill_between(s.label_t - t0, 0, 1, where=lab == 1, color='green', alpha=0.15, transform=a.get_xaxis_transform())
ax[0].set_ylim(0, 8); ax[0].set_ylabel('error [m]'); ax[0].legend(ncol=4, fontsize=8); ax[0].grid(alpha=0.3)
ax[1].set_ylabel('overlap'); ax[1].set_xlabel('t [s] (orange: indoors)')
m = np.load(os.path.join(DATA, f'map_{mp}.npz'))
occ = m['hits'] >= 3
lo = m['origin']
ax[2].imshow(occ.T, origin='lower', cmap='gray_r', extent=[lo[0], lo[0] + occ.shape[0] * 0.1, lo[1], lo[1] + occ.shape[1] * 0.1])
ax[2].plot(s.gt[:, 1], s.gt[:, 2], 'k--', lw=0.8, label='GT')
ax[2].plot(G[:, 1], G[:, 2], '.', color='gray', ms=2, label='GNSS')
pad = 15
ax[2].set_xlim(s.gt[:, 1].min() - pad, s.gt[:, 1].max() + pad); ax[2].set_ylim(s.gt[:, 2].min() - pad, s.gt[:, 2].max() + pad)
ax[2].legend(fontsize=8); ax[2].set_aspect('equal')
out = os.path.join(DATA, 'plots'); os.makedirs(out, exist_ok=True)
fn = os.path.join(out, f'{name}_{mp}_b{bias}_{"-".join(tags)}.png')
fig.savefig(fn, dpi=75, bbox_inches='tight'); print(fn)
