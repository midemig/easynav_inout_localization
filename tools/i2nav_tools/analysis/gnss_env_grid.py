#!/usr/bin/env python3
"""The GNSS environment grid of the URJC campus for inout_sim's data-driven GNSS profiles
(inout_sim/gnss_model.py: GnssEnvGrid): per 1 m cell and ground level, roof and sky blocked at the
antenna (0.383 m over the ground: base_footprint -> gps_link), with gnss_predict.py's definitions
(the ones the model was fitted with) on the campus Bonxai map.

Ground levels: the walkable surfaces (the campus NavMap exported as OBJ), up to L per cell, merged
when closer than 2 m in height.

usage: gnss_env_grid.py <ground.obj> <out.npz> [--cell 1.0]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnss_predict as GP  # noqa: E402

ANT = 0.383
L = 3


def main():
    args = sys.argv[1:]
    cell = 1.0
    if '--cell' in args:
        i = args.index('--cell'); cell = float(args[i + 1]); del args[i:i + 2]
    V, F = [], []
    for line in open(args[0]):
        if line.startswith('v '):
            V.append(line.split()[1:4])
        elif line.startswith('f '):
            F.append([int(x.split('/')[0]) for x in line.split()[1:4]])
    V, F = np.array(V, float), np.array(F, int) - 1
    T = V[F]
    G = np.concatenate([V, T.mean(1)])
    lo = np.floor(G[:, :2].min(0)) - 1.0
    ij = np.floor((G[:, :2] - lo) / cell).astype(int)
    nx, ny = ij.max(0) + 2
    z = np.full((nx, ny, L), np.nan)
    order = np.lexsort((G[:, 2], ij[:, 1], ij[:, 0]))
    ij, gz = ij[order], G[order, 2]
    key = ij[:, 0] * ny + ij[:, 1]
    starts = np.flatnonzero(np.r_[True, np.diff(key) != 0])
    ends = np.r_[starts[1:], len(key)]
    for a, b in zip(starts, ends):
        levels = []
        for v in gz[a:b]:                  # sorted: a new level when 2 m above the last one
            if not levels or v - levels[-1][-1] > 2.0:
                levels.append([v])
            else:
                levels[-1].append(v)
        for k, lv in enumerate(levels[:L]):
            z[ij[a, 0], ij[a, 1], k] = np.median(lv)
    cells = np.argwhere(np.isfinite(z))
    pts = np.c_[lo + (cells[:, :2] + 0.5) * cell, z[cells[:, 0], cells[:, 1], cells[:, 2]] + ANT]
    print(f'{len(cells)} cell levels ({nx} x {ny} cells of {cell} m)', flush=True)
    Gm = GP.load_map()
    roof = np.zeros(z.shape, bool)
    sky = np.zeros(z.shape)
    for a in range(0, len(pts), 20000):
        p = pts[a:a + 20000]
        c = cells[a:a + 20000]
        prof = GP.sky_profile(Gm, p)
        sky[c[:, 0], c[:, 1], c[:, 2]] = np.clip((prof - 15.0) / 75.0, 0, 1).mean(1)
        roof[c[:, 0], c[:, 1], c[:, 2]] = GP.roof(Gm, p)
        print(f'  {min(a + 20000, len(pts))}/{len(pts)}', flush=True)
    np.savez_compressed(args[1], lo=lo, cell=cell, z=z, roof=roof, sky=sky)
    print(f'roof {roof[np.isfinite(z)].mean() * 100:.0f} % of the cells, sky blocked median '
          f'{np.median(sky[np.isfinite(z)]):.2f}; wrote {args[1]}')


if __name__ == '__main__':
    main()
