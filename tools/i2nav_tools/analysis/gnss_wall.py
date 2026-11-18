#!/usr/bin/env python3
"""GNSS errors next to walls (multipath) in the i2Nav-Robot sequences.

For each fix of a receiver (F9P single point by default, or the OEM719 RTK):
- the true antenna position, from the ground truth (base_footprint in the map frame) and the
  antenna lever arm;
- the error of the fix in the map frame (E, N);
- the surroundings from the 3D map (Bonxai occupied voxels, map frame): a sky mask (highest
  obstruction elevation per azimuth sector, a proxy for which satellites can be seen: the dataset
  has no satellite data) and the nearest wall (tall structure above the antenna, a straight
  line fitted to it: tangent and normal);
- the error split into the wall's normal (perpendicular) and tangent (along) components, and the
  receiver's reported deviation (isotropic: the F9P reports the same sigma in E and N).

Control: in the open, the same split along the robot's heading and across it.

usage: gnss_wall.py --seq <seq> [--receiver f9p|oem7] --out <dir>
       gnss_wall.py --seq <seq> --desc <descriptor.yaml> --out <dir>   (other datasets)
  descriptor: georef (yaml with the map frame's origin and antenna_in_base_footprint), gt (TUM,
  base_footprint in the map frame), fixes (npz: t (unix), lat, lon, alt, sigma), bonxai (pcd),
  receiver (a name)
"""

import os
import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from i2nav_common import Calibration, MapFrame, gps_to_unix, load_pos

I2NAV = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws')) / 'i2nav'
MAPS = Path(__file__).resolve().parents[3] / 'easynav_hybrid_localizer/maps/i2nav'
MAPS_ANALYSIS = I2NAV / 'maps'  # sequences prepared with ANALYSIS_ONLY=1
CALIB = I2NAV / 'raw/calibration.yaml'
N_AZ = 72  # 5 deg sectors


def read_xyz_pcd(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'DATA binary\n') + len(b'DATA binary\n')
    return np.frombuffer(raw[i:], dtype='<f4').reshape(-1, 3).astype(np.float64)


COL = 0.5     # wall columns (m)


def wall_columns(pts, route):
    """Columns of the map that are walls: a vertical surface continuous from near the ground (at
    least 70 % of 0.5-4 m above the route's ground occupied). Isolated trunks, cars and hedges
    fail it, or the straight-line fit later. Returns their centres (x, y) and top heights above
    the ground."""
    rt = cKDTree(route[:, :2])
    d, j = rt.query(pts[:, :2], distance_upper_bound=40.0)
    ok = np.isfinite(d)
    p = pts[ok]
    h = p[:, 2] - route[j[ok], 2]
    key = np.floor(p[:, :2] / COL).astype(np.int64)
    ck = key[:, 0] * 1_000_003 + key[:, 1]
    order = np.argsort(ck)
    ck, h, key = ck[order], h[order], key[order]
    starts = np.r_[0, np.nonzero(np.diff(ck))[0] + 1]
    ends = np.r_[starts[1:], len(ck)]
    cells = np.arange(0.5, 4.0, 0.2)
    xy, top = [], []
    for a, b in zip(starts, ends):
        hh = h[a:b]
        band = hh[(hh > 0.5) & (hh < 4.0)]
        if len(band) < 0.7 * len(cells):
            continue
        filled = len(np.unique(np.floor((band - 0.5) / 0.2)))
        if filled >= 0.7 * len(cells):
            xy.append((key[a] + 0.5) * COL)
            top.append(hh.max())
    return np.array(xy).reshape(-1, 2), np.array(top)


def surroundings(ant, ground, pts_tree, pts, wall_tree, wall_xy, wall_top, radius=30.0):
    """At an antenna position (and its ground height): sky mask (max obstruction elevation per
    azimuth sector, deg), overhead cover (points less than 2 m away horizontally, 1-15 m above
    the antenna: a roof or a tree's crown), and the nearest wall (distance, tangent, normal
    towards the antenna, height above the antenna and elevation seen from it)."""
    mask = np.zeros(N_AZ)
    cover = 0
    idx = pts_tree.query_ball_point(ant[:2], radius)
    if idx:
        p = pts[idx]
        dz = p[:, 2] - ant[2]
        d = np.hypot(p[:, 0] - ant[0], p[:, 1] - ant[1])
        up = dz > 0.5
        p, dz, d = p[up], dz[up], d[up]
        if len(p):
            elev = np.degrees(np.arctan2(dz, np.maximum(d, 0.1)))
            az = (np.degrees(np.arctan2(p[:, 0] - ant[0], p[:, 1] - ant[1])) + 360) % 360
            np.maximum.at(mask, (az // (360 / N_AZ)).astype(int), elev)
            cover = int(((d < 2.0) & (dz > 1.0) & (dz < 15.0)).sum())
    wall = None
    if len(wall_xy):
        dist0, j = wall_tree.query(ant[:2])
        if dist0 < radius:
            nb = wall_tree.query_ball_point(wall_xy[j], 4.0)
            if len(nb) >= 6:
                xy = wall_xy[nb]
                c = xy.mean(0)
                w, v = np.linalg.eigh(np.cov((xy - c).T))
                tangent = v[:, 1]
                linearity = 1.0 - w[0] / max(w[1], 1e-9)
                normal = np.array([-tangent[1], tangent[0]])
                if normal @ (ant[:2] - c) < 0:
                    normal = -normal
                dist = abs(normal @ (ant[:2] - c))
                height = float(np.median(wall_top[nb]) - (ant[2] - ground))
                wall = dict(dist=dist, tangent=tangent, normal=normal, linearity=linearity,
                            height=height,
                            elev=float(np.degrees(np.arctan2(height, max(dist, 0.1)))))
    return mask, cover, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--receiver', default='f9p', choices=('f9p', 'oem7'))
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--wall-dist', type=float, default=12.0)
    ap.add_argument('--wall-elev', type=float, default=25.0)
    ap.add_argument('--lag', default='auto',
                    help="the receiver's solution lag (s): a number, or 'auto' to estimate it "
                         "(the shift of the fixes' times that minimises their median error)")
    ap.add_argument('--desc', type=Path, help='descriptor of a sequence of another dataset')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq = args.seq
    desc = yaml.safe_load(open(args.desc)) if args.desc else None

    if desc:
        g = yaml.safe_load(open(desc['georef']))
        lever = np.array(g['antenna_in_base_footprint'], dtype=float)
        gt = np.loadtxt(desc['gt'])
        name = desc.get('receiver', 'gnss')
        fx = np.load(desc['fixes'])
        pos = np.stack([fx['t'], fx['lat'], fx['lon'], fx['alt'], fx['sigma'], fx['sigma'],
                        fx['sigma']], 1)
        t = fx['t']
    else:
        g = yaml.safe_load(open(I2NAV / f'ros2/{seq}_georef.yaml'))
        calib = Calibration(CALIB)
        lever = calib.T_bf_gps[:3, 3]
        gt = np.loadtxt(I2NAV / f'ros2/{seq}_gt_map.tum')
        name = 'F9P' if args.receiver == 'f9p' else 'OEM7'
        pos = load_pos(I2NAV / f'raw_direct/{seq}/{seq}_{name}_GNSS.pos')
        t = gps_to_unix(g['gps_week'], pos[:, 0])
    mf = MapFrame(g['latitude_origin'], g['longitude_origin'], g['altitude_origin'])
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]  # strictly increasing times
    slerp = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))
    # Within the ground truth, and with a solution (no-fix epochs come with sigmas of 100s of m)
    ok = (t > gt[0, 0]) & (t < gt[-1, 0]) & (pos[:, 4] < 30.0)
    pos, t = pos[ok], t[ok]
    fix = mf.from_geo(pos[:, 1], pos[:, 2], pos[:, 3])
    sigma_h = pos[:, 4]          # = pos[:, 5]: the same in N and E
    # The F9P's solution lags the true position (its navigation filter): along the motion that
    # would look like an error. The fix at t is compared with the truth at t + lag.
    if args.lag == 'auto':
        cand = np.arange(-1.5, 1.51, 0.05)
        med = []
        for dt in cand:
            tt = np.clip(t + dt, gt[0, 0], gt[-1, 0])
            b = np.stack([np.interp(tt, gt[:, 0], gt[:, k]) for k in (1, 2)], 1) + \
                slerp(tt).apply(lever)[:, :2]
            med.append(np.median(np.hypot(*(fix[:, :2] - b).T)))
        lag = float(cand[int(np.argmin(med))])
    else:
        lag = float(args.lag)
    print(f'{seq} {name}: solution lag {lag:+.2f} s')
    t_fix = t
    t = np.clip(t + lag, gt[0, 0], gt[-1, 0])
    R = slerp(t)
    base = np.stack([np.interp(t, gt[:, 0], gt[:, k]) for k in (1, 2, 3)], 1)
    ant = base + R.apply(lever)
    err = fix[:, :2] - ant[:, :2]
    heading = R.apply([1.0, 0.0, 0.0])[:, :2]
    heading /= np.linalg.norm(heading, axis=1, keepdims=True)
    speed = np.r_[0, np.hypot(*np.diff(base[:, :2], axis=0).T) / np.maximum(np.diff(t), 1e-3)]

    bonxai = Path(desc['bonxai']) if desc else MAPS / f'{seq}_bonxai.pcd'
    pts = read_xyz_pcd(bonxai if bonxai.exists() else MAPS_ANALYSIS / f'{seq}_bonxai.pcd')
    tree = cKDTree(pts[:, :2])
    wall_xy, wall_top = wall_columns(pts, gt[:, 1:4])
    wall_tree = cKDTree(wall_xy)
    print(f'{seq}: {len(wall_xy)} wall columns of {COL} m')
    masks, covers, walls = [], [], []
    for a, b in zip(ant, base):
        m, c, w = surroundings(a, b[2], tree, pts, wall_tree, wall_xy, wall_top)
        masks.append(m)
        covers.append(c)
        walls.append(w)
    masks, covers = np.array(masks), np.array(covers)
    covered = covers > 30          # under a roof or a tree's crown
    sky_open = (masks < 15).mean(1)   # fraction of azimuths clear above 15 deg elevation

    near = np.array([w is not None and w['dist'] < args.wall_dist and
                     w['elev'] > args.wall_elev and w['linearity'] > 0.85 for w in walls])
    near &= ~covered
    is_open = np.array([w is None or w['dist'] > 20 for w in walls]) & ~covered

    e_perp = np.array([e @ w['normal'] if w else np.nan for e, w in zip(err, walls)])
    e_par = np.array([e @ w['tangent'] if w else np.nan for e, w in zip(err, walls)])
    e_lon = np.einsum('ij,ij->i', err, heading)
    e_lat = err[:, 0] * -heading[:, 1] + err[:, 1] * heading[:, 0]

    def stats(a, b, sig, label):
        if len(a) < 10:
            return None
        return dict(label=label, n=len(a),
                    mean_a=float(a.mean()), std_a=float(a.std()), rms_a=float(np.sqrt((a**2).mean())),
                    mean_b=float(b.mean()), std_b=float(b.std()), rms_b=float(np.sqrt((b**2).mean())),
                    sigma=float(np.sqrt((sig**2).mean())))

    rows = []
    rows.append(stats(e_perp[near], e_par[near], sigma_h[near],
                      'near wall: perpendicular | along'))
    rows.append(stats(e_lat[is_open & (speed > 0.3)], e_lon[is_open & (speed > 0.3)],
                      sigma_h[is_open & (speed > 0.3)], 'open (control): across | along heading'))
    rows.append(stats(e_lat[near], e_lon[near], sigma_h[near],
                      'near wall: across | along heading'))
    rows.append(stats(e_lat[covered & (speed > 0.3)], e_lon[covered & (speed > 0.3)],
                      sigma_h[covered & (speed > 0.3)], 'under cover: across | along heading'))

    # Stretches along one wall: consecutive near-wall fixes with the wall's direction stable
    segs, cur = [], []
    moving = speed > 0.2
    for i in range(len(t)):
        # The same wall: same direction and on the same side (not the opposite wall of a
        # corridor, which the nearest wall can alternate with)
        if near[i] and moving[i] and cur and walls[i]['normal'] @ walls[cur[-1]]['normal'] > 0.95 \
                and t[i] - t[cur[-1]] < 3.5:
            cur.append(i)
        else:
            if len(cur) >= 15:
                segs.append(cur)
            cur = [i] if near[i] and moving[i] else []
    if len(cur) >= 15:
        segs.append(cur)
    def bias_on(axis, a, b):
        """Mean error on an axis over the fixes in [a, b) s (NaN with fewer than 5)."""
        w = (t >= a) & (t < b)
        return float((err[w] @ axis).mean()) if w.sum() >= 5 else float('nan')

    seg_rows = []
    for s_ in segs:
        s_ = np.array(s_)
        a, b = e_perp[s_], e_par[s_]
        n_mean = np.nanmean(np.array([walls[i]['normal'] for i in s_]), axis=0)
        n_mean /= np.linalg.norm(n_mean)
        C = np.cov(np.stack([a, b]))     # (perp, along), without the mean
        wv, vv = np.linalg.eigh(C)
        ang = math.degrees(math.atan2(abs(vv[1, 1]), abs(vv[0, 1])))  # major axis vs normal
        seg_rows.append(dict(
            t0=float(t[s_[0]] - gt[0, 0]), t1=float(t[s_[-1]] - gt[0, 0]), n=len(s_),
            dist=float(np.median([walls[i]['dist'] for i in s_])),
            elev=float(np.median([walls[i]['elev'] for i in s_])),
            height=float(np.median([walls[i]['height'] for i in s_])),
            sky_open=float(sky_open[s_].mean()),
            mean_perp=float(a.mean()), std_perp=float(a.std()), rms_perp=float(np.sqrt((a**2).mean())),
            mean_par=float(b.mean()), std_par=float(b.std()), rms_par=float(np.sqrt((b**2).mean())),
            sigma=float(np.sqrt((sigma_h[s_]**2).mean())), major_vs_normal_deg=ang,
            x=float(ant[s_, 0].mean()), y=float(ant[s_, 1].mean()),
            # The same normal's bias before and after (the robot away from that wall)
            perp_before=bias_on(n_mean, t[s_[0]] - 60, t[s_[0]] - 5),
            perp_after=bias_on(n_mean, t[s_[-1]] + 5, t[s_[-1]] + 60),
            par_before=bias_on(np.array([-n_mean[1], n_mean[0]]), t[s_[0]] - 60, t[s_[0]] - 5),
            par_after=bias_on(np.array([-n_mean[1], n_mean[0]]), t[s_[-1]] + 5, t[s_[-1]] + 60),
            # the means on the stretch's mean normal and tangent (the per-fix ones are above)
            mean_perp_n=float((err[s_] @ n_mean).mean()),
            mean_par_n=float((err[s_] @ np.array([-n_mean[1], n_mean[0]])).mean()),
            wall_before=float(np.nanmedian(np.array([w['dist'] if w else np.nan for w in walls])[
                (t >= t[s_[0]] - 60) & (t < t[s_[0]] - 5)])) if ((t >= t[s_[0]] - 60) &
                                                                (t < t[s_[0]] - 5)).any() else float('nan')))

    # Control: how anisotropic the error is in the open by chance, over windows as long as the
    # stretches (20 fixes), in the robot's frame (across | along its heading)
    ratios, windows = [], []
    idx_open = np.nonzero(is_open & (speed > 0.2))[0]
    k = 0
    while k + 20 <= len(idx_open):
        w = idx_open[k:k + 20]
        if t[w[-1]] - t[w[0]] > 25:
            k += 1
            continue
        hd = heading[w].mean(0)
        hd /= np.linalg.norm(hd)
        lat_axis = np.array([-hd[1], hd[0]])
        el, eo = err[w] @ lat_axis, err[w] @ hd
        ratios.append(np.sqrt((el**2).mean()) / np.sqrt((eo**2).mean()))
        windows.append(dict(t0=float(t[w[0]] - gt[0, 0]), n=20,
                            mean_lat=float(el.mean()), std_lat=float(el.std()),
                            rms_lat=float(np.sqrt((el**2).mean())),
                            mean_lon=float(eo.mean()), std_lon=float(eo.std()),
                            rms_lon=float(np.sqrt((eo**2).mean())),
                            sigma=float(np.sqrt((sigma_h[w]**2).mean())),
                            lat_before=bias_on(lat_axis, t[w[0]] - 60, t[w[0]] - 5),
                            lon_before=bias_on(hd, t[w[0]] - 60, t[w[0]] - 5)))
        k += 20      # windows do not overlap
    ratios = np.array(ratios)
    control = dict(windows=len(ratios))
    if len(ratios):
        lr = np.abs(np.log(ratios))
        control.update(median_ratio=float(np.exp(np.median(np.log(ratios)))),
                       frac_ratio_over_2=float(np.mean(lr > math.log(2))),
                       frac_ratio_over_3=float(np.mean(lr > math.log(3))))
    res = dict(seq=seq, receiver=name, lag=lag, fixes=len(t), near_wall=int(near.sum()),
               open=int(is_open.sum()), covered=int(covered.sum()),
               summary=[r for r in rows if r], stretches=seg_rows, open_window_control=control,
               open_windows=windows)
    with open(args.out / f'{seq}_{args.receiver}.yaml', 'w') as f:
        yaml.safe_dump(res, f, sort_keys=False)
    np.savez(args.out / f'{seq}_{args.receiver}.npz', t=t - gt[0, 0], err=err, sigma=sigma_h,
             e_perp=e_perp, e_par=e_par, e_lon=e_lon, e_lat=e_lat, near=near, open=is_open,
             covered=covered, cover=covers, sky_open=sky_open, masks=masks, ant=ant,
             wall_xy=wall_xy, speed=speed,
             wall_dist=np.array([w['dist'] if w else np.nan for w in walls]),
             wall_elev=np.array([w['elev'] if w else np.nan for w in walls]),
             normal=np.array([w['normal'] if w else [np.nan, np.nan] for w in walls]))
    print(f'{seq} {name}: {len(t)} fixes, near a wall {near.sum()}, open {is_open.sum()}, '
          f'covered {covered.sum()}, stretches along one wall {len(seg_rows)}')
    for r in res['summary']:
        print(f"  {r['label']:42s} n={r['n']:4d}  rms {r['rms_a']:5.2f} | {r['rms_b']:5.2f} m  "
              f"std {r['std_a']:5.2f} | {r['std_b']:5.2f}  mean {r['mean_a']:+5.2f} | "
              f"{r['mean_b']:+5.2f}  reported sigma {r['sigma']:.2f}")
    if control['windows']:
        print(f"  control, 20-fix windows in the open: {control['windows']}, rms across/along "
              f"ratio beyond 2x (either way) in {100 * control['frac_ratio_over_2']:.0f}%, beyond "
              f"3x in {100 * control['frac_ratio_over_3']:.0f}%")
    for r in seg_rows:
        print(f"  stretch {r['t0']:6.0f}-{r['t1']:6.0f} s n={r['n']:3d} wall {r['dist']:4.1f} m, "
              f"{r['height']:4.1f} m high ({r['elev']:3.0f} deg), sky open {r['sky_open']:.2f} | "
              f"perp rms {r['rms_perp']:5.2f} (mean {r['mean_perp']:+5.2f}, std {r['std_perp']:4.2f}) "
              f"along rms {r['rms_par']:5.2f} (mean {r['mean_par']:+5.2f}, std {r['std_par']:4.2f}) "
              f"sigma {r['sigma']:.2f}  major axis {r['major_vs_normal_deg']:3.0f} deg from normal")


if __name__ == '__main__':
    main()
