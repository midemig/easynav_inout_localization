"""Real URJC sequences (extract.py --real) into the bench format: ground truth of the 2026-11-13 bags
(inout_sim/config/urjc_<r>_trajectory.txt, one pose per scan, old map frame -> old2new), scans levelled with the
IMU's pitch (its sign is inverted on this robot), in/out labels from the simulated twin's label positions.
Then the cross-sequence maps: map_real-full_<r> from the other sequences' scans, map_real-indoor_<r> from those
taken under a roof."""
import os

import numpy as np
from scipy.spatial import cKDTree

from benchlib import DATA, GridMap, Seq, rot, sequences
from extract import FRAMES, yaw_of

CXY = np.array(FRAMES['old2new_cxy'])
ROUTES = ('gi1', 'gi2', 'gb1', 'gc1')


def old2new(P):
    return P + np.c_[P, np.ones(len(P))] @ CXY


# labels where the simulated sequences drove
P, Lb = [], []
for n in sequences():
    s = Seq(n)
    P.append(s.gt_at(s.label_t)[:, :2]); Lb.append(s.label)
P, Lb = np.concatenate(P)[::10], np.concatenate(Lb)[::10]
tree = cKDTree(P)

for r in ROUTES:
    d = dict(np.load(os.path.join(DATA, f'real_{r}.npz')))
    g = np.loadtxt(os.path.expanduser(f'~/inout_ws/src/inout_sim/config/urjc_{r}_trajectory.txt'))
    n = min(len(g), len(d['all_scan_t']))
    t = d['all_scan_t'][:n]
    yaw = np.array([yaw_of(q) for q in g[:n, 4:8]])
    xy = old2new(g[:n, 1:3])
    ahead = old2new(g[:n, 1:3] + np.c_[np.cos(yaw), np.sin(yaw)])
    yaw = np.arctan2(ahead[:, 1] - xy[:, 1], ahead[:, 0] - xy[:, 0])
    dist, k = tree.query(xy)
    lab = np.where(dist < 3.0, Lb[k], 2).astype(np.int8)
    # level the scans: pitch = -imu pitch (minus its mean offset to the ground truth, ~0.5 deg: ignored)
    off, pts = d['scan_off'], d['scan_pts'].astype(np.float32) * 0.01
    out = np.empty_like(d['scan_pts'])
    for i in range(len(d['scan_t'])):
        p = pts[off[i]:off[i + 1]]
        pi = -d['scan_rp'][i, 1]
        c, s = np.cos(pi), np.sin(pi)
        q = p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
        out[off[i]:off[i + 1]] = np.round(q * 100).astype(np.int16)
    gps = d['gps'].copy()
    np.savez_compressed(os.path.join(DATA, f'realseq_{r}.npz'), odom=d['odom'], imu=d['imu'], gps=gps,
                        gt=np.column_stack([t, xy, yaw]), label_t=t, label=lab, scan_t=d['scan_t'],
                        scan_off=off, scan_pts=out)
    print(r, 'indoor share', np.mean(lab == 0).round(2), 'covered', np.mean(lab == 1).round(2))

seqs = {r: Seq(f'realseq_{r}') for r in ROUTES}
lo = np.min([s.gt[:, 1:3].min(0) for s in seqs.values()], 0) - 40
hi = np.max([s.gt[:, 1:3].max(0) for s in seqs.values()], 0) + 40
shape = tuple(np.ceil((hi - lo) / 0.1).astype(int))
for r in ROUTES:
    full, indoor = GridMap(lo, shape), GridMap(lo, shape)
    for o, s in seqs.items():
        if o == r:
            continue
        g, lab = s.gt_at(s.scan_t), s.label_at(s.scan_t)
        for i in range(0, len(s.scan_t), 2):
            w = s.scan2d(i, cell=0.1, max_range=20.0) @ rot(g[i, 2]).T + g[i, :2]
            full.add(w)
            if lab[i] == 0:
                indoor.add(w)
    full.save(os.path.join(DATA, f'map_real-full_realseq_{r}.npz'))
    indoor.save(os.path.join(DATA, f'map_real-indoor_realseq_{r}.npz'))
    print('maps', r, flush=True)
