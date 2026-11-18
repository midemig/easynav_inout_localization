#!/usr/bin/env python3
"""Satellite visibility from the 3D map: line of sight (LOS) or blocked (NLOS) for every tracked
satellite at every epoch, by casting the ray from the true antenna position towards the
satellite (elevation, azimuth) through the occupied voxels of the map.

Checks the classification with the receiver's own measurements (NLOS: lower C/N0, longer
pseudorange: the reflection's extra path) and relates the visibility to the position error and
to the reported accuracy.

The map only has what the LiDAR saw: structures above its vertical field of view (tall
buildings close by) are missing, so NLOS is underestimated at high elevations.

usage: sat_visibility.py --sats <seq>_satellites.npy --desc <descriptor.yaml> --out <dir> --seq S
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy import stats
from scipy.spatial.transform import Rotation, Slerp

from i2nav_common import MapFrame

VOX = 0.2


def read_xyz_pcd(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'DATA binary\n') + len(b'DATA binary\n')
    return np.frombuffer(raw[i:], dtype='<f4').reshape(-1, 3).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sats', required=True, type=Path)
    ap.add_argument('--desc', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--max-range', type=float, default=80.0)
    args = ap.parse_args()
    desc = yaml.safe_load(open(args.desc))
    g = yaml.safe_load(open(desc['georef']))
    lever = np.array(g['antenna_in_base_footprint'], dtype=float)
    mf = MapFrame(g['latitude_origin'], g['longitude_origin'], g['altitude_origin'])
    gt = np.loadtxt(desc['gt'])
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
    sl = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))

    # Occupancy grid of the map
    pts = read_xyz_pcd(desc['bonxai'])
    lo = pts.min(0) - 1.0
    idx = np.floor((pts - lo) / VOX).astype(int)
    shape = idx.max(0) + 2
    occ = np.zeros(shape, dtype=bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    top = pts[:, 2].max()

    sats = np.load(args.sats)      # t, sat, sys, prn, cn0, el, az, psr residual, gnss time
    t = sats[:, 0]
    ok = (t > gt[0, 0]) & (t < gt[-1, 0]) & np.isfinite(sats[:, 4])
    sats = sats[ok]
    t = sats[:, 0]
    R = sl(t)
    base = np.stack([np.interp(t, gt[:, 0], gt[:, k]) for k in (1, 2, 3)], 1)
    ant = base + R.apply(lever)
    el, az = np.radians(sats[:, 5]), np.radians(sats[:, 6])
    d = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], 1)
    # Ray marching from 1 m away (the robot itself) until the ray leaves the mapped volume
    blocked = np.zeros(len(sats), dtype=bool)
    hit_dist = np.full(len(sats), np.nan)
    for s_ in np.arange(1.0, args.max_range, VOX / 2):
        p = ant + d * s_
        inside = (p[:, 2] <= top) & ~blocked
        if not inside.any():
            break
        k = np.floor((p[inside] - lo) / VOX).astype(int)
        valid = ((k >= 0) & (k < shape)).all(1)
        hit = np.zeros(inside.sum(), dtype=bool)
        hit[valid] = occ[k[valid, 0], k[valid, 1], k[valid, 2]]
        ii = np.nonzero(inside)[0][hit]
        blocked[ii] = True
        hit_dist[ii] = s_

    # The pseudorange residual relative to the epoch's LOS satellites (the receiver's clock and
    # the common part of the atmosphere cancel)
    res = sats[:, 7]
    epochs = sats[:, 8]
    rel = np.full(len(sats), np.nan)
    for e in np.unique(epochs):
        m = epochs == e
        los = m & ~blocked
        if los.sum() >= 3:
            rel[m] = res[m] - np.median(res[los])
    cn0 = sats[:, 4]
    print(f'{args.seq}: {len(sats)} satellite observations, {blocked.mean() * 100:.0f}% NLOS '
          f'(blocked by the mapped structure)')
    for name, m in (('LOS', ~blocked), ('NLOS', blocked)):
        print(f'  {name:4s} n={m.sum():5d}  C/N0 median {np.median(cn0[m]):5.1f} dB-Hz  elevation '
              f'median {np.median(sats[m, 5]):4.0f} deg  pseudorange excess median '
              f'{np.nanmedian(rel[m]):+6.1f} m (p90 {np.nanpercentile(rel[m], 90):+6.1f})')
    # Same elevation band: is the C/N0 drop due to the blocking and not to the low elevation?
    for a, b in ((10, 30), (30, 50), (50, 90)):
        band = (sats[:, 5] >= a) & (sats[:, 5] < b)
        if (band & blocked).sum() >= 10 and (band & ~blocked).sum() >= 10:
            u = stats.mannwhitneyu(cn0[band & ~blocked], cn0[band & blocked], alternative='greater')
            print(f'  elevation {a}-{b} deg: C/N0 LOS {np.median(cn0[band & ~blocked]):.1f} vs NLOS '
                  f'{np.median(cn0[band & blocked]):.1f} dB-Hz (n {(band & ~blocked).sum()} / '
                  f'{(band & blocked).sum()}, Mann-Whitney p = {u.pvalue:.2g})')

    # Per epoch: number of NLOS satellites against the position error and the reported accuracy
    fx = np.load(desc['fixes'])
    ft = fx['t']
    fix = mf.from_geo(fx['lat'], fx['lon'], fx['alt'])[:, :2]
    rows = []
    for e in np.unique(epochs):
        m = epochs == e
        tt = t[m][0]
        j = int(np.argmin(np.abs(ft - tt)))
        if abs(ft[j] - tt) > 0.6:
            continue
        a_ = ant[m][0]
        rows.append((tt, m.sum(), blocked[m].sum(), np.hypot(*(fix[j] - a_[:2])), fx['sigma'][j],
                     np.median(cn0[m])))
    rows = np.array(rows)
    if len(rows) > 10:
        r1 = stats.spearmanr(rows[:, 2] / rows[:, 1], rows[:, 3])
        r2 = stats.spearmanr(rows[:, 2] / rows[:, 1], rows[:, 4])
        print(f'  per epoch ({len(rows)}): NLOS fraction vs position error: Spearman '
              f'{r1.statistic:+.2f} (p = {r1.pvalue:.2g}); vs reported sigma: {r2.statistic:+.2f} '
              f'(p = {r2.pvalue:.2g})')
        for a, b in ((0, 0.2), (0.2, 0.5), (0.5, 1.01)):
            m = (rows[:, 2] / rows[:, 1] >= a) & (rows[:, 2] / rows[:, 1] < b)
            if m.sum():
                print(f'    NLOS fraction {a:.1f}-{b:.1f}: {m.sum():3d} epochs, error median '
                      f'{np.median(rows[m, 3]):5.2f} m, reported sigma median '
                      f'{np.median(rows[m, 4]):5.2f} m')
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / f'{args.seq}_visibility.npz', sats=sats, blocked=blocked,
             hit_dist=hit_dist, rel_psr=rel, epochs=rows)


if __name__ == '__main__':
    main()
