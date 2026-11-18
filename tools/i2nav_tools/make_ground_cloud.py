#!/usr/bin/env python3
"""Keeps, of a cloud with viewpoints (build_map_cloud.py), only the drivable surface for the
NavMap: the points near the height of the ground-truth route close to them. Car roofs, tables,
ramps' sides and ceilings would otherwise become NavMap surfaces, and the AMCL particles (placed
on the NavMap) could climb onto them. The Bonxai map keeps the whole cloud.

usage: make_ground_cloud.py --cloud <viewpoints.pcd> --gt <seq>_gt_map.tum --out <ground.pcd>
                            [--radius 8.0] [--dz 0.25]
"""

import argparse

import numpy as np
from scipy.spatial import cKDTree

FIELDS = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('vp_x', '<f4'), ('vp_y', '<f4'),
          ('vp_z', '<f4')]


def read_pcd(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'DATA binary\n') + len(b'DATA binary\n')
    return np.frombuffer(raw[i:], dtype=FIELDS)


def write_pcd(path, rec):
    n = len(rec)
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
           'FIELDS x y z vp_x vp_y vp_z\nSIZE 4 4 4 4 4 4\nTYPE F F F F F F\n'
           'COUNT 1 1 1 1 1 1\n'
           f'WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n')
    with open(path, 'wb') as f:
        f.write(hdr.encode())
        f.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cloud', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--radius', type=float, default=8.0, help='horizontal reach of the route (m)')
    ap.add_argument('--dz', type=float, default=0.25, help='height band around the route (m)')
    args = ap.parse_args()

    cloud = read_pcd(args.cloud)
    gt = np.loadtxt(args.gt)
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]  # strictly increasing times
    # Route sampled every ~0.3 m
    keep = [0]
    for k in range(1, len(gt)):
        if np.hypot(*(gt[k, 1:3] - gt[keep[-1], 1:3])) > 0.3:
            keep.append(k)
    route = gt[keep, 1:4]
    tree = cKDTree(route[:, :2])
    xy = np.stack([cloud['x'], cloud['y']], 1)
    ground = np.zeros(len(cloud), dtype=bool)
    step = 2_000_000
    for a in range(0, len(cloud), step):
        b = min(len(cloud), a + step)
        # Several route samples: under a ramp or a bridge the route passes at several heights
        d, idx = tree.query(xy[a:b], k=8, distance_upper_bound=args.radius)
        ok = np.isfinite(d)
        zr = np.where(ok, route[np.minimum(idx, len(route) - 1), 2], np.nan)
        dz = np.abs(cloud['z'][a:b, None] - zr)
        ground[a:b] = np.nanmin(np.where(ok, dz, np.inf), axis=1) < args.dz
    write_pcd(args.out, cloud[ground])
    print(f'{ground.sum()} of {len(cloud)} points on the drivable surface -> {args.out}')


if __name__ == '__main__':
    main()
