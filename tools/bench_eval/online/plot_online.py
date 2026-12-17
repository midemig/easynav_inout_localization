"""Trajectories on the map and error over time of finished online runs of one bench sequence.
    python plot_online.py <seq> <map> <out.png> <label>=<tag>[@<pose topic>] ..."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract  # noqa: E402,F401
from benchlib import DATA, LEVER, Seq, rot  # noqa: E402

RUNS = os.environ.get('OUT', os.path.expanduser('~/inout_data/eval/online/runs'))
ns = {'__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_online.py')}
src = open(ns['__file__']).read().split('tags, mp = ')[0]
name, mp, out = sys.argv[1:4]
s = Seq(name)
t0 = s.gt[0, 0]
fig, ax = plt.subplots(1, 2, figsize=(19, 9), gridspec_kw=dict(width_ratios=[1.15, 1]))
m = np.load(os.path.join(DATA, f'map_{mp}.npz'))
occ, lo = m['hits'] >= 3, m['origin']
ax[0].imshow(occ.T, origin='lower', cmap='gray_r', extent=[lo[0], lo[0] + occ.shape[0] * 0.1, lo[1], lo[1] + occ.shape[1] * 0.1])
G = s.gps[s.gps[:, 6] >= 0]
ax[0].plot(G[:, 1], G[:, 2], '.', color='0.6', ms=3, label='GNSS (fixes)')
ax[0].plot(s.gt[:, 1], s.gt[:, 2], 'k--', lw=1.2, label='ground truth')
colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:orange', 'tab:purple']
for k, a in enumerate(sys.argv[4:]):
    label, rest = a.split('=')
    tag, _, topic = rest.partition('@')
    os.environ['POSE_TOPIC'] = topic or '/localizer_node/arbiter/pose'
    env = dict(ns)
    exec(src, env)
    r = env['load'](os.path.join(RUNS, f'{tag}_{mp}_{name}'))
    r = r[(r[:, 0] >= s.gt[0, 0]) & (r[:, 0] <= s.gt[-1, 0])]
    g = s.gt_at(r[:, 0])
    e = np.hypot(r[:, 1] - g[:, 0], r[:, 2] - g[:, 1])
    ax[0].plot(r[:, 1], r[:, 2], lw=1.3, color=colors[k], label=f'{label} ({e.mean():.2f} m)')
    ax[1].plot(r[:, 0] - t0, e, lw=1.1, color=colors[k], label=label)
gg = s.gt_at(G[:, 0])
ge = np.hypot(*(G[:, 1:3] - gg[:, :2] - np.stack([rot(a) @ LEVER for a in gg[:, 2]])).T)
ax[1].plot(G[:, 0] - t0, ge, '.', color='0.6', ms=3, label='GNSS error')
ax[1].fill_between(s.label_t - t0, 0, 1, where=s.label == 0, color='orange', alpha=0.15,
                   transform=ax[1].get_xaxis_transform(), label='indoors')
pad = 12
ax[0].set_xlim(s.gt[:, 1].min() - pad, s.gt[:, 1].max() + pad)
ax[0].set_ylim(s.gt[:, 2].min() - pad, s.gt[:, 2].max() + pad)
ax[0].set_aspect('equal'); ax[0].legend(fontsize=9, loc='best'); ax[0].set_xlabel('x [m]'); ax[0].set_ylabel('y [m]')
ax[0].set_title(f'{name}: map known to the localizers ({mp}) in black')
ax[1].set_ylim(0, float(os.environ.get('YMAX', 6))); ax[1].set_xlabel('t [s]'); ax[1].set_ylabel('horizontal error [m]')
ax[1].grid(alpha=0.3); ax[1].legend(fontsize=9)
fig.savefig(out, dpi=110, bbox_inches='tight')
print(out)
