#!/usr/bin/env python3
"""Data of the covariance-on-the-map viewer: for each sequence analysed by gnss_transitions.py, a
top view of its 3D map (PNG: red = obstacles 0.3-2.5 m above the route, green = structure above
2.5 m: roofs and canopies; the viewer tints them) and a JSON with the epochs (true antenna
position, fix, reported deviations, NEES, context), the route with its cover label and the bias
(mean error over 30 s windows, every 10 s).

usage: gnss_covmap_export.py <gnss_transitions dir> <out dir>
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.spatial import cKDTree

from gnss_transitions import HLW, PKG, read_xyz_pcd

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
MAX_PX = 2000


def map_path(ds, seq):
    if ds == 'urjc':
        return PKG / 'maps/urjc_two_floors_bonxai.pcd'
    if ds == 'fp':
        return HLW / f'fusionportable/prepared/{seq}/{seq}_map.pcd'
    p = PKG / f'maps/i2nav/{seq}_bonxai.pcd'
    return p if p.exists() else HLW / f'i2nav/maps/{seq}_bonxai.pcd'


def route_z(ds, seq, R, tg):
    """Height of the ground truth's frame along the route (base_footprint for i2Nav, base_link
    for URJC, body_imu for FusionPortable), for the height bands of the map."""
    if ds == 'urjc':
        short = {'prueba_00': 'p00', 'prueba_03': 'p03'}[seq]
        r = np.load(HLW / f'analysis/{short}_ref_map.npz')
        t, z = r['stamps'] * 1e-9, r['poses'][:, 2, 3]
    elif ds == 'fp':
        g = np.load(HLW / f'fusionportable/prepared/{seq}/gnss_eval.npz')
        t, z = g['gt_t'], g['gt_xyz'][:, 2]
    else:
        g = np.loadtxt(HLW / f'i2nav/ros2/{seq}_gt_map.tum')
        t, z = g[:, 0], g[:, 3]
    return np.interp(tg + t[0], t, z)


index = []
for y in sorted(D.glob('*.yaml')):
    R = yaml.safe_load(open(y))
    A = np.load(y.with_suffix('.npz'), allow_pickle=True)
    ds, seq = y.stem.split('_', 1)
    tg, ant = A['tg'], A['ant_g']
    zr = route_z(ds, seq, R, tg)
    pts = read_xyz_pcd(map_path(ds, seq))
    lo = ant.min(0) - 30
    hi = ant.max(0) + 30
    m = (pts[:, 0] > lo[0]) & (pts[:, 0] < hi[0]) & (pts[:, 1] > lo[1]) & (pts[:, 1] < hi[1])
    pts = pts[m]
    # height relative to the nearest route point (two floors at URJC: the nearest in 3D)
    tr = cKDTree(np.c_[ant, zr * 3.0])
    _, j = tr.query(np.c_[pts[:, :2], pts[:, 2] * 3.0])
    dz = pts[:, 2] - zr[j]
    d2, _ = cKDTree(ant).query(pts[:, :2])
    keep = d2 < 60
    pts, dz = pts[keep], dz[keep]
    span = hi - lo
    res = max(span.max() / MAX_PX, 0.1)
    W, H = int(np.ceil(span[0] / res)), int(np.ceil(span[1] / res))
    ix = ((pts[:, 0] - lo[0]) / res).astype(int).clip(0, W - 1)
    iy = (H - 1 - (pts[:, 1] - lo[1]) / res).astype(int).clip(0, H - 1)
    img = np.zeros((H, W, 4), np.uint8)
    dz += {'i2nav': 0.0, 'urjc': 0.11, 'fp': 1.85}[ds]   # route frame's height over the ground
    obs = (dz > 0.3) & (dz < 2.5)         # walls, obstacles
    roof = dz >= 2.5
    for band, ch in ((obs, 0), (roof, 1)):
        cnt = np.zeros((H, W), np.float32)
        np.add.at(cnt, (iy[band], ix[band]), 1.0)
        v = np.clip(np.sqrt(cnt / max(np.percentile(cnt[cnt > 0], 90), 1)) * 255, 0, 255) \
            if (cnt > 0).any() else cnt
        img[..., ch] = v.astype(np.uint8)
    img[..., 3] = 255
    name = y.stem
    Image.fromarray(img, 'RGBA').save(OUT / f'{name}_map.png', optimize=True)

    t, v = A['t'], A['valid']
    fxy = A['fix_xy']
    gxy = fxy - A['err']
    # true antenna position also for epochs without a solution
    gx = np.interp(t, tg, ant[:, 0])
    gy = np.interp(t, tg, ant[:, 1])
    gxy = np.where(np.isfinite(gxy), gxy, np.c_[gx, gy])
    ctxc = {'open': 0, 'pre-entry': 1, 'covered': 2, 'post-exit': 3}
    r2 = lambda a: [None if not np.isfinite(x) else round(float(x), 2) for x in a]
    ep = dict(t=r2(t), gx=r2(gxy[:, 0] - lo[0]), gy=r2(gxy[:, 1] - lo[1]),
              fx=r2(fxy[:, 0] - lo[0]), fy=r2(fxy[:, 1] - lo[1]),
              sx=r2(np.where(v, A['sig'][:, 0], np.nan)), sy=r2(np.where(v, A['sig'][:, 1], np.nan)),
              e=r2(np.where(v, A['e'], np.nan)), nees=r2(np.where(v, A['nees'], np.nan)),
              ctx=[ctxc.get(c, 0) for c in A['ctx']])
    # mean error over 30 s windows (every 10 s): the bias, drawn from the mean true position
    bias = dict(t=[], x=[], y=[], mx=[], my=[])
    rate = v.sum() / max(t[v][-1] - t[v][0], 1)
    for tc in np.arange(t[0] + 15, t[-1] - 15, 10.0):
        w = v & (np.abs(t - tc) <= 15)
        if w.sum() < 0.5 * 30 * rate:
            continue
        mu = A['err'][w].mean(0)
        g = gxy[w].mean(0)
        for k_, val in (('t', tc), ('x', g[0] - lo[0]), ('y', g[1] - lo[1]), ('mx', mu[0]), ('my', mu[1])):
            bias[k_].append(round(float(val), 2))
    step = max(1, len(tg) // 3000)
    route = dict(x=r2(ant[::step, 0] - lo[0]), y=r2(ant[::step, 1] - lo[1]),
                 cov=[int(c) for c in A['covered_g'][::step]])
    meta = dict(key=name, name=R['name'], dataset=ds, receiver=R['receiver'],
                duration=round(R['duration'], 1), res=res, w=W, h=H,
                width_m=round(W * res, 1), height_m=round(H * res, 1),
                stretches=[[round(a, 1), round(b, 1)] for a, b in R['stretches']],
                open_med=round(R['open_med'], 2), lag=R['lag'], gt_note=R['gt_note'])
    with open(OUT / f'{name}.json', 'w') as f:
        json.dump(dict(meta=meta, ep=ep, route=route, bias=bias), f, separators=(',', ':'))
    index.append({k: meta[k] for k in ('key', 'name', 'dataset', 'receiver', 'duration')})
    print(f'{name}: {W}x{H} px at {res:.2f} m/px, {len(t)} epochs')
order = {'urjc': 0, 'i2nav': 1, 'fp': 2}
index.sort(key=lambda m: (order[m['dataset']], m['name']))
with open(OUT / 'index.json', 'w') as f:
    json.dump(index, f)
