"""EasyNav maps of the simulated bench world from the extracted sequences (../extract.py) and their ground
truth: Bonxai clouds (full, and indoor: scans taken under a roof) and a NavMap of the (flat) ground around the
routes. Writes <out>/bench_{full,indoor}_bonxai.pcd and <out>/bench.navmap with navmap_from_viewpoints."""
import os
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchlib import Seq, sequences  # noqa: E402

out = sys.argv[1]
HDR = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
       'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
       'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n')


def write(fn, data):
    with open(fn, 'wb') as f:
        f.write((HDR % (len(data), len(data))).encode())
        f.write(data.astype(np.float32).tobytes())


def dedup(a, size=0.1):
    k = np.floor(a[:, :3] / size).astype(np.int64)
    _, i = np.unique(k[:, 0] * 1000003 + k[:, 1] * 1009 + k[:, 2], return_index=True)
    return a[i]


full, indoor, route = [], [], []
for n in sequences():
    s = Seq(n)
    g, lab = s.gt_at(s.scan_t), s.label_at(s.scan_t)
    route.append(s.gt[::5, 1:3])
    last = None
    for i in range(len(s.scan_t)):
        if last is not None and np.hypot(*(g[i, :2] - last[:2])) < 0.5 and abs(g[i, 2] - last[2]) < 0.2:
            continue
        last = g[i]
        p = s.pts[s.off[i]:s.off[i + 1]].astype(np.float32) * 0.01
        c, sn = np.cos(g[i, 2]), np.sin(g[i, 2])
        w = np.column_stack([c * p[:, 0] - sn * p[:, 1] + g[i, 0], sn * p[:, 0] + c * p[:, 1] + g[i, 1], p[:, 2]])
        d = np.column_stack([w, np.tile([g[i, 0], g[i, 1], 0.9], (len(w), 1))])
        full.append(d)
        if lab[i] == 0:
            indoor.append(d)
    full, indoor = [dedup(np.concatenate(full))], [dedup(np.concatenate(indoor))] if indoor else []
    print(n, len(full[0]), flush=True)
write(os.path.join(out, 'full_vp.pcd'), full[0])
write(os.path.join(out, 'indoor_vp.pcd'), indoor[0])
# the ground: flat, within 5 m of the routes
route = np.concatenate(route)
lo, hi = route.min(0) - 6, route.max(0) + 6
gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 0.15), np.arange(lo[1], hi[1], 0.15))
G = np.column_stack([gx.ravel(), gy.ravel()])
d, k = cKDTree(route).query(G)
G = G[d < 5.0]
write(os.path.join(out, 'ground_vp.pcd'), np.column_stack([G, np.zeros(len(G)), route[k[d < 5.0]], np.full(len(G), 0.9)]))
for a in (['--input', f'{out}/ground_vp.pcd', '--navmap', f'{out}/bench.navmap'],
          ['--input', f'{out}/full_vp.pcd', '--bonxai', f'{out}/bench_full_bonxai.pcd'],
          ['--input', f'{out}/indoor_vp.pcd', '--bonxai', f'{out}/bench_indoor_bonxai.pcd']):
    subprocess.run(['ros2', 'run', 'easynav_hybrid_localizer', 'navmap_from_viewpoints'] + a, check=True)
