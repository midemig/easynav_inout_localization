"""Grid maps of the simulated campus from the ground truth: full, and indoor (scans taken under a roof)."""
import os
import sys

import numpy as np

from benchlib import DATA, GridMap, Seq, rot, sequences

names = sys.argv[1:] or sequences()
lo, hi = np.array([1e9, 1e9]), np.array([-1e9, -1e9])
seqs = [Seq(n) for n in names]
for s in seqs:
    lo, hi = np.minimum(lo, s.gt[:, 1:3].min(0)), np.maximum(hi, s.gt[:, 1:3].max(0))
lo, hi = lo - 40, hi + 40
shape = tuple(np.ceil((hi - lo) / 0.1).astype(int))
full, indoor = GridMap(lo, shape), GridMap(lo, shape)
for s in seqs:
    g = s.gt_at(s.scan_t)
    lab = s.label_at(s.scan_t)
    last = None
    for i in range(0, len(s.scan_t)):
        if last is not None and np.hypot(*(g[i, :2] - last[:2])) < 0.5 and abs(g[i, 2] - last[2]) < 0.2:
            continue
        last = g[i]
        w = s.scan2d(i, cell=0.1, max_range=25.0) @ rot(g[i, 2]).T + g[i, :2]
        full.add(w)
        if lab[i] == 0:
            indoor.add(w)
    print(s.name, flush=True)
full.save(os.path.join(DATA, 'map_full.npz'))
indoor.save(os.path.join(DATA, 'map_indoor.npz'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(22, 11))
for a, m, t in zip(ax, (full, indoor), ('full', 'indoor')):
    a.imshow((m.hits >= 3).T, origin='lower', cmap='gray_r',
             extent=[lo[0], lo[0] + shape[0] * 0.1, lo[1], lo[1] + shape[1] * 0.1])
    for s in seqs:
        a.plot(s.gt[::20, 1], s.gt[::20, 2], lw=0.5)
    a.set_title(t)
fig.savefig(os.path.join(DATA, 'maps.png'), dpi=110, bbox_inches='tight')
