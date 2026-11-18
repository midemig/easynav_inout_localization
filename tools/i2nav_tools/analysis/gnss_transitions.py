#!/usr/bin/env python3
"""GNSS accuracy across indoor/outdoor transitions, and how realistic its reported covariance is.

For each sequence (a receiver's fixes, a ground truth independent of that receiver, a 3D map):
- every epoch of the receiver (also those without a solution) with its horizontal error against
  the true antenna position (ground truth + lever arm, after the receiver's solution lag) and its
  reported deviations;
- whether the antenna is under cover, from the map alone (points of a roof or a tree's crown
  above it), along the whole ground truth: the entries and exits are the changes of that label,
  so they do not depend on the receiver;
- around every entry and exit, the error, the reported sigma and the availability of fixes, and
  the times that characterise them (fix lost, error over 2 / 5 m, first fix, convergence);
- the consistency of the reported covariance: NEES (chi-square, 2 dof) and |e| / sigma, by
  context (open, before an entry, covered, after an exit), and the stretches in which the
  receiver is overconfident;
- a ground-truth-free estimate of the GNSS noise (phase 1 of the research): the residuals of the
  fixes against the wheel odometry rigidly aligned to them over a sliding window.

usage: gnss_transitions.py <dataset>:<seq> [...] --out <dir>
  datasets: i2nav (F9P), urjc (prueba_00, prueba_03), fp (FusionPortable, prepared descriptor),
            sim (INOUT simulations: <world>_<run>_<profile>)
"""

import os
import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

HLW = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws'))
PKG = Path(__file__).resolve().parents[3] / 'easynav_hybrid_localizer'
NO_FIX_SIGMA = 30.0     # a reported deviation over this is no solution (no-fix epochs: 100s of m)
ROOF_MAX = 6.0          # m above the antenna: a ceiling, not a tall tree's crown
COVER_MIN = 6           # of 8 sectors blocked above 70 deg: under cover
NEES99 = 9.21           # chi-square, 2 dof, 99 %
LONG = 30.0             # s under cover: an indoor stretch (shorter: a covered passage)
RATE = 2.0              # Hz of the cover label along the ground truth


def read_xyz_pcd(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'DATA binary\n') + len(b'DATA binary\n')
    hdr = raw[:i].decode(errors='replace').split('\n')
    fields = next(h for h in hdr if h.startswith('FIELDS')).split()[1:]
    sizes = [int(s) for s in next(h for h in hdr if h.startswith('SIZE')).split()[1:]]
    n = int(next(h for h in hdr if h.startswith('POINTS')).split()[1])
    rec = sum(sizes)
    a = np.frombuffer(raw[i:i + n * rec], dtype=np.uint8).reshape(n, rec)
    off = np.cumsum([0] + sizes)
    cols = [a[:, off[k]:off[k] + 4].copy().view('<f4')[:, 0] for k in range(3)]
    assert fields[:3] == ['x', 'y', 'z']
    return np.stack(cols, 1).astype(np.float64)


def read_odom_ros2(bag, topic='/odom'):
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.LATEST)
    out = []
    with Reader(bag) as r:
        con = [c for c in r.connections if c.topic == topic]
        for c, t, raw in r.messages(connections=con):
            m = ts.deserialize_cdr(raw, c.msgtype)
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            st = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            out.append((st, m.pose.pose.position.x, m.pose.pose.position.y, yaw))
    return np.array(out)


# ---------------------------------------------------------------------------- loaders
# Each returns: name, gt_t, gt_xyz (base in the map frame), gt_R (Rotation or None: yaw from the
# motion), lever (base -> antenna), fix_t, fix_xy (map frame, NaN without a solution), sig (N x 2,
# deviations along map x, y), pts (map cloud), odom (t, x, y, yaw or None), lag range

def load_i2nav(seq):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from i2nav_common import Calibration, MapFrame, gps_to_unix, load_pos
    I2 = HLW / 'i2nav'
    g = yaml.safe_load(open(I2 / f'ros2/{seq}_georef.yaml'))
    lever = Calibration(I2 / 'raw_direct/calibration.yaml').T_bf_gps[:3, 3]
    gt = np.loadtxt(I2 / f'ros2/{seq}_gt_map.tum')
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
    pos = load_pos(I2 / f'raw_direct/{seq}/{seq}_F9P_GNSS.pos')
    t = gps_to_unix(g['gps_week'], pos[:, 0])
    mf = MapFrame(g['latitude_origin'], g['longitude_origin'], g['altitude_origin'])
    xy = mf.from_geo(pos[:, 1], pos[:, 2], pos[:, 3])[:, :2]
    sig = pos[:, [5, 4]]          # std lat, lon -> map x (east), y (north)
    bad = sig.max(1) > NO_FIX_SIGMA
    xy[bad] = np.nan
    pm = PKG / f'maps/i2nav/{seq}_bonxai.pcd'
    pts = read_xyz_pcd(pm if pm.exists() else I2 / f'maps/{seq}_bonxai.pcd')
    odom = read_odom_ros2(I2 / f'ros2/{seq}')
    return dict(name=f'i2Nav {seq}', dataset='i2nav', receiver='u-blox F9P', gt_t=gt[:, 0],
                gt_xyz=gt[:, 1:4], gt_R=Rotation.from_quat(gt[:, 4:8]), lever=lever, fix_t=t,
                fix_xy=xy, sig=sig, pts=pts, odom=odom, lag_range=1.5,
                gt_note='i2Nav ground truth (navigation-grade INS + RTK, post-processed)')


# URJC runs: two_floors (map urjc_two_floors) and the GPS sequences of 2026-11-13 (campus map:
# two_floors' mapping run plus those sequences, $H/analysis/make_campus_map.py)
URJC_SHORT = {'prueba_00': 'p00', 'prueba_01': 'p01', 'prueba_02': 'p02', 'prueba_03': 'p03',
              'gps_inout_1': 'gi1', 'gps_inout_2': 'gi2', 'gps_inout_bridge_1': 'gb1',
              'gps_inout_canyon': 'gc1'}


def load_urjc(run):
    from pyproj import Proj
    A = HLW / 'analysis'
    short = URJC_SHORT[run]
    ref = np.load(A / f'{short}_ref_map.npz')
    basic = np.load(A / f'{short}_basic.npz')
    P = ref['poses']
    gt_t = ref['stamps'] * 1e-9
    keep = np.r_[True, np.diff(gt_t) > 0]
    gt_t, P = gt_t[keep], P[keep]
    gps = basic['gps']
    t = gps[:, 0] * 1e-9          # reception time: the receiver's stamps come from another clock
    e, n = Proj(proj='utm', zone=30, ellps='WGS84')(gps[:, 4], gps[:, 3])
    xy = np.stack([e - 430170.0, n - 4459530.0], 1)
    sig = np.sqrt(gps[:, [6, 7]])
    xy[(gps[:, 2] < 0) | (sig.max(1) > NO_FIX_SIGMA)] = np.nan
    od = basic['odom']
    odom = np.stack([od[:, 0] * 1e-9, od[:, 2], od[:, 3], od[:, 5]], 1)
    return dict(name=f'URJC {run}', dataset='urjc', receiver='GNSS /gps/fix (robot)',
                gt_t=gt_t, gt_xyz=P[:, :3, 3], gt_R=Rotation.from_matrix(P[:, :3, :3]),
                lever=np.array([-0.240, 0.095, 0.0]), fix_t=t, fix_xy=xy, sig=sig,
                pts=read_xyz_pcd(PKG / ('maps/urjc_two_floors_bonxai.pcd' if run.startswith('prueba')
                                         else 'maps/urjc_campus_bonxai.pcd')), odom=odom,
                lag_range=3.0,
                gt_note='LiDAR reference trajectory (scan matching against the map), '
                        'georeferenced with a robust fit to the GNSS of both runs')


def load_fp(seq):
    """FusionPortable, from the descriptor written by prepare_fusionportable.py."""
    D = HLW / 'fusionportable/prepared' / seq
    d = np.load(D / 'gnss_eval.npz')
    meta = yaml.safe_load(open(D / 'gnss_eval.yaml'))
    odom = d['odom'] if 'odom' in d.files and len(d['odom']) else None
    return dict(name=f'FusionPortable {seq}', dataset='fp', receiver=meta['receiver'],
                gt_t=d['gt_t'], gt_xyz=d['gt_xyz'], gt_R=None, lever=np.array(meta['lever']),
                fix_t=d['fix_t'], fix_xy=d['fix_xy'], sig=d['sig'],
                pts=read_xyz_pcd(D / meta['map']), odom=odom, lag_range=1.5,
                gt_note=meta['gt_note'])


def load_sim(seq):
    """An INOUT simulation run (src/inout_sim), prepared with scripts/prepare_sim_run.py:
    seq = <world>_<run>_<profile>, e.g. corridor_s1_f9p."""
    import sqlite3
    from rosbags.typesys import Stores, get_typestore
    world, run, prof = seq.split('_')
    D = HLW / 'sim/prepared'
    gt = np.loadtxt(D / f'{world}_{run}_gt.tum')
    d = np.load(D / f'{world}_{run}_{prof}.npz')
    ts = get_typestore(Stores.LATEST)
    db = sqlite3.connect(str(sorted((HLW / f'sim/bags/{world}_{run}').glob('*.db3'))[0]))
    od = []
    for (raw,) in db.execute("SELECT m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
                             "WHERE t.name = '/odom' ORDER BY m.timestamp"):
        m = ts.deserialize_cdr(raw, 'nav_msgs/msg/Odometry')
        q = m.pose.pose.orientation
        od.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.pose.pose.position.x,
                   m.pose.pose.position.y,
                   math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
    return dict(name=f'Sim {world} {run} ({prof})', dataset='sim', receiver=f'emulado {prof}',
                gt_t=gt[:, 0], gt_xyz=gt[:, 1:4], gt_R=Rotation.from_quat(gt[:, 4:8]),
                lever=np.array([0.0, 0.0, 1.0]), fix_t=d['t'], fix_xy=d['fix_xy'], sig=d['sig'],
                pts=read_xyz_pcd(D / f'{world}_bonxai.pcd'), odom=np.array(od), lag_range=0.5,
                gt_note='Gazebo ground truth; GNSS emulated (inout_sim/gnss_emulator)')


# ---------------------------------------------------------------------------- analysis

def yaw_from_motion(t, xyz):
    """Heading from the ground-truth positions (ground truth without orientation)."""
    d = np.gradient(xyz[:, :2], t, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    moving = np.hypot(*d.T) > 0.1
    idx = np.where(moving, np.arange(len(t)), 0)
    np.maximum.accumulate(idx, out=idx)
    return np.unwrap(yaw[idx])


def antenna_at(S, tq):
    tq = np.clip(tq, S['gt_t'][0], S['gt_t'][-1])
    base = np.stack([np.interp(tq, S['gt_t'], S['gt_xyz'][:, k]) for k in range(3)], 1)
    if S['gt_R'] is not None:
        R = S['_slerp'](tq)
        return base + R.apply(S['lever']), base
    yaw = np.interp(tq, S['gt_t'], S['_yaw'])
    c, s = np.cos(yaw), np.sin(yaw)
    lx, ly = S['lever'][:2]
    ant = base.copy()
    ant[:, 0] += c * lx - s * ly
    ant[:, 1] += s * lx + c * ly
    return ant, base


def cover_counts(pts, ant, elev_min=70.0, sectors=8, max_dz=ROOF_MAX):
    """Overhead cover: of `sectors` azimuth sectors, how many have a map point 1-max_dz m above
    the antenna at more than elev_min deg of elevation (a ceiling blocks them all; a wall beside
    the robot, a few). Only low structures count: the crowns of tall trees, and the upper floors
    of a building seen from the street next to it, are higher."""
    tree = cKDTree(pts[:, :2])
    k = 1.0 / math.tan(math.radians(elev_min))
    out = np.zeros(len(ant), int)
    for i, a in enumerate(ant):
        idx = tree.query_ball_point(a[:2], max_dz * k)
        if not idx:
            continue
        p = pts[idx]
        dz = p[:, 2] - a[2]
        d = np.hypot(p[:, 0] - a[0], p[:, 1] - a[1])
        m = (dz > 1.0) & (dz < max_dz) & (d < dz * k)
        if m.any():
            az = np.arctan2(p[m, 1] - a[1], p[m, 0] - a[0])
            # points almost straight above count in every sector
            sec = ((az + math.pi) / (2 * math.pi) * sectors).astype(int) % sectors
            hit = np.zeros(sectors, bool)
            hit[sec] = True
            if (d[m] < 0.3).any():
                hit[:] = True
            out[i] = int(hit.sum())
    return out


def clean_label(lab, n_min):
    """Removes runs shorter than n_min samples (first short covered runs, then short open gaps)."""
    lab = lab.copy()
    for val in (True, False):
        k = 0
        while k < len(lab):
            j = k
            while j < len(lab) and lab[j] == lab[k]:
                j += 1
            if lab[k] == val and j - k < n_min and k > 0 and j < len(lab):
                lab[k:j] = not val
            k = j
    return lab


def runs(lab, t):
    """(start, end) times of the True runs."""
    out = []
    d = np.diff(np.r_[0, lab.astype(int), 0])
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        out.append((t[a], t[min(b, len(t) - 1)] if b < len(t) else t[-1]))
    return out


def window_residuals(S, ft, fxy, valid, win=20.0, min_fixes=8):
    """Phase-1, ground-truth free: for each fix, the wheel odometry over the last `win` s rigidly
    aligned (2D, robust) to the fixes in that window; the fix's residual and the window's RMS."""
    od = S['odom']
    res = np.full(len(ft), np.nan)
    rms = np.full(len(ft), np.nan)
    if od is None:
        return res, rms
    ok = valid & (ft > od[0, 0]) & (ft < od[-1, 0])
    ox = np.interp(ft, od[:, 0], od[:, 1])
    oy = np.interp(ft, od[:, 0], od[:, 2])
    O = np.stack([ox, oy], 1)
    for i in np.nonzero(ok)[0]:
        w = ok & (ft > ft[i] - win) & (ft <= ft[i])
        if w.sum() < min_fixes:
            continue
        A, B = O[w], fxy[w]
        wt = np.ones(len(A))
        for _ in range(5):
            ca, cb = (wt[:, None] * A).sum(0) / wt.sum(), (wt[:, None] * B).sum(0) / wt.sum()
            H = ((A - ca) * wt[:, None]).T @ (B - cb)
            U, _, Vt = np.linalg.svd(H)
            Rm = Vt.T @ U.T
            if np.linalg.det(Rm) < 0:
                Vt[1] *= -1
                Rm = Vt.T @ U.T
            r = np.linalg.norm((A - ca) @ Rm.T + cb - B, axis=1)
            c = max(1.5 * np.median(r), 0.3)
            wt = 1.0 / (1.0 + (r / c) ** 2)
        res[i] = r[-1]
        rms[i] = np.sqrt(np.median(r ** 2))
    return res, rms


def first(cond, tau):
    k = np.nonzero(cond)[0]
    return float(tau[k[0]]) if len(k) else float('nan')


def analyse(S):
    gt_t = S['gt_t']
    if S['gt_R'] is not None:
        S['_slerp'] = Slerp(gt_t, S['gt_R'])
    else:
        S['_yaw'] = yaw_from_motion(gt_t, S['gt_xyz'])
    t0 = gt_t[0]
    ft = S['fix_t']
    inside = (ft > gt_t[0]) & (ft < gt_t[-1])
    ft, fxy, sig = ft[inside], S['fix_xy'][inside], S['sig'][inside]
    valid = np.isfinite(fxy[:, 0])

    # Cover label along the ground truth
    tg = np.arange(gt_t[0], gt_t[-1], 1.0 / RATE)
    ant_g, base_g = antenna_at(S, tg)
    cov_g = cover_counts(S['pts'], ant_g)
    covered = clean_label(cov_g >= COVER_MIN, int(3 * RATE))
    speed_g = np.r_[0, np.hypot(*np.diff(base_g[:, :2], axis=0).T) * RATE]
    stretches = runs(covered, tg)

    # Solution lag: shift of the fixes' times minimising their median error in the open
    cov_at_fix = np.interp(ft, tg, covered.astype(float)) > 0.5
    good = valid & ~cov_at_fix & (sig.max(1) < 5)
    best, lag = np.inf, 0.0
    for dt in np.arange(-S['lag_range'], S['lag_range'] + 1e-9, 0.05):
        a, _ = antenna_at(S, ft[good] + dt)
        m = np.median(np.hypot(*(fxy[good] - a[:, :2]).T))
        if m < best:
            best, lag = m, float(dt)
    ant, base = antenna_at(S, ft + lag)
    err = fxy - ant[:, :2]
    e = np.hypot(*err.T)
    s_h = np.sqrt((sig ** 2).mean(1))            # per-axis rms reported deviation
    nees = (err[:, 0] / sig[:, 0]) ** 2 + (err[:, 1] / sig[:, 1]) ** 2
    ratio = e / s_h
    cov_f = np.interp(ft, tg, cov_g)
    res_w, rms_w = window_residuals(S, ft, fxy, valid)

    # Context of each epoch
    entries = [a for a, b in stretches if a > tg[0] + 1]
    exits = [b for a, b in stretches if b < tg[-1] - 1]
    ctx = np.where(cov_at_fix, 'covered', 'open').astype(object)
    for a in entries:
        ctx[(~cov_at_fix) & (ft >= a - 30) & (ft < a)] = 'pre-entry'
    for b in exits:
        ctx[(~cov_at_fix) & (ft > b) & (ft <= b + 60)] = 'post-exit'

    # The receiver's normal level in the open (far from any transition): thresholds of the events
    o = valid & (ctx == 'open')
    if o.sum() < 30:
        o = valid & np.isin(ctx, ['open', 'post-exit', 'pre-entry'])
    open_med = float(np.median(e[o])) if o.any() else float('nan')
    open_p95 = float(np.percentile(e[o], 95)) if o.any() else float('nan')
    thr = max(open_p95, 1.0)
    base_open_s = float(np.median(s_h[o])) if o.any() else 1.0

    # Event-aligned profiles and times
    tau = np.arange(-60, 120.01, 1.0)
    events = []
    for a, b in stretches:
        # Window: up to the neighbouring stretches (for an indoor stretch, only the neighbouring
        # indoor ones: a short covered passage nearby does not cut its profile)
        nb = [(aa, bb) for aa, bb in stretches if b - a < LONG or bb - aa >= LONG]
        prev_open = max([bb for aa, bb in nb if bb <= a] + [tg[0]])
        next_open = min([aa for aa, bb in nb if aa >= b] + [tg[-1]])
        for kind, tc in (('entry', a), ('exit', b)):
            if (kind == 'entry' and a <= tg[0] + 1) or (kind == 'exit' and b >= tg[-1] - 1):
                continue
            lo = (prev_open if kind == 'entry' else a) - tc     # valid window around tc
            hi = (b if kind == 'entry' else next_open) - tc
            # profile: per 1 s bin, the epoch nearest to tc + tau
            prof = {k: np.full(len(tau), np.nan) for k in ('e', 's', 'valid', 'nees', 'res')}
            k = np.searchsorted(ft, tc + tau).clip(1, len(ft) - 1)
            k = np.where(np.abs(ft[k - 1] - tc - tau) < np.abs(ft[k] - tc - tau), k - 1, k)
            near = (np.abs(ft[k] - tc - tau) < 0.6) & (tau >= lo) & (tau <= hi)
            prof['valid'][near] = valid[k[near]]
            for key, arr in (('e', e), ('s', s_h), ('nees', nees), ('res', res_w)):
                prof[key][near] = np.where(valid[k[near]], arr[k[near]], np.nan)
            rel = ft - tc
            win = (rel >= lo) & (rel <= hi)
            pre = win & valid & (rel < -5) & (rel > -60)
            base_e = float(np.median(e[pre])) if pre.sum() >= 3 else float('nan')
            base_s = float(np.median(s_h[pre])) if pre.sum() >= 3 else float('nan')
            ev = dict(kind=kind, t=float(tc - t0), covered_s=float(b - a),
                      open_before_s=float(a - prev_open), open_after_s=float(next_open - b),
                      base_err=base_e, base_sigma=base_s,
                      speed=float(np.interp(tc, tg, speed_g)),
                      x=float(np.interp(tc, tg, ant_g[:, 0])), y=float(np.interp(tc, tg, ant_g[:, 1])))
            if kind == 'entry':
                w = win & (rel >= -10)
                v = valid[w]
                r = rel[w]
                # fix lost: start of the first outage (>= 3 s without a solution) after -10 s
                lost = float('nan')
                vt = r[v]
                if len(vt):
                    gaps = np.nonzero(np.diff(np.r_[vt, min(hi, r[-1] if len(r) else hi)]) >= 3.0)[0]
                    if len(gaps):
                        lost = float(vt[gaps[0]])
                elif len(r):
                    lost = -10.0
                def onset(cond):
                    """First tau >= -10 at which cond holds for 2 consecutive valid epochs."""
                    c = np.nonzero(v & cond)[0]
                    for i in c:
                        nxt = np.nonzero(v & (r > r[i]))[0]
                        if len(nxt) and cond[nxt[0]]:
                            return float(r[i])
                    return float('nan')
                ev.update(
                    fix_lost=lost,
                    err_thr=onset(e[w] > thr), err5=onset(e[w] > 5.0), err10=onset(e[w] > 10.0),
                    sigma2x=onset(s_h[w] > 2 * max(base_s, 0.5)), sigma5=onset(s_h[w] > 5.0),
                    peak_err=float(np.nanmax(np.where(v & (r > 0), e[w], np.nan)))
                    if (v & (r > 0)).any() else float('nan'),
                    avail_covered=float(v[r > 0].mean()) if (r > 0).any() else float('nan'),
                    overconf_covered=float((nees[w][v & (r > 0)] > NEES99).mean())
                    if (v & (r > 0)).any() else float('nan'))
            else:
                w = win & (rel > -1e9)
                v = valid[w]
                r = rel[w]
                after = r >= -5
                # first fix: only if there was no solution in the last 5 s under cover
                outage = not (v & (r >= -5) & (r < 0)).any()
                ff = first(v & (r >= -5), r) if outage else float('nan')

                def settle(thr_, arr, hold=10.0):
                    """First tau >= -5 from which the valid epochs stay under thr_ for hold s."""
                    for i in np.nonzero(v & after & (arr < thr_))[0]:
                        nxt = (r >= r[i]) & (r < r[i] + hold) & v
                        if (r[-1] >= r[i] + hold or r[-1] >= hi - 0.5) and (arr[nxt] < thr_).all():
                            return float(r[i])
                    return float('nan')
                ev.update(
                    outage=bool(outage), first_fix=ff, conv_thr=settle(thr, e[w]),
                    conv5=settle(5.0, e[w]), sigma_conv=settle(max(2 * base_open_s, 1.0), s_h[w]),
                    first5_err=float(np.nanmedian(e[w][v & after][:5])) if (v & after).any() else float('nan'),
                    first5_nees=float(np.nanmedian(nees[w][v & after][:5])) if (v & after).any() else float('nan'),
                    overconf_60=float((nees[w][v & (r >= 0) & (r < 60)] > NEES99).mean())
                    if (v & (r >= 0) & (r < 60)).any() else float('nan'),
                    max_err_60=float(np.nanmax(np.where(v & (r >= 0) & (r < 60), e[w], np.nan)))
                    if (v & (r >= 0) & (r < 60)).any() else float('nan'))
            ev['profile'] = {kk: vv.tolist() for kk, vv in prof.items()}
            events.append(ev)

    # Overconfident stretches: >= 3 consecutive valid epochs with NEES over the 99 % gate
    over = valid & (nees > NEES99)
    episodes = []
    k = 0
    while k < len(ft):
        if over[k]:
            j = k
            while j + 1 < len(ft) and over[j + 1] and ft[j + 1] - ft[j] < 2.5:
                j += 1
            if j - k + 1 >= 3:
                sl = slice(k, j + 1)
                episodes.append(dict(t0=float(ft[k] - t0), dur=float(ft[j] - ft[k] + 1),
                                     n=j - k + 1, max_err=float(e[sl].max()),
                                     med_err=float(np.median(e[sl])),
                                     med_sigma=float(np.median(s_h[sl])),
                                     ratio=float(np.median(e[sl] / s_h[sl])),
                                     ctx=max(set(ctx[sl]), key=list(ctx[sl]).count)))
            k = j + 1
        else:
            k += 1

    return dict(name=S['name'], dataset=S['dataset'], receiver=S['receiver'], lag=lag,
                open_med=open_med, open_p95=open_p95, thr=thr, open_sigma=base_open_s,
                gt_note=S['gt_note'], duration=float(gt_t[-1] - t0),
                n_epochs=int(len(ft)), n_valid=int(valid.sum()),
                stretches=[(float(a - t0), float(b - t0)) for a, b in stretches],
                events=events, episodes=episodes, tau=tau.tolist(),
                arrays=dict(t=ft - t0, valid=valid, err=err, e=e, s=s_h, sig=sig, nees=nees,
                            ratio=ratio, ctx=ctx.astype(str), cover=cov_f, res_w=res_w,
                            rms_w=rms_w, tg=tg - t0, cov_g=cov_g, covered_g=covered,
                            ant_g=ant_g[:, :2], fix_xy=fxy, speed_g=speed_g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    loaders = dict(i2nav=load_i2nav, urjc=load_urjc, fp=load_fp, sim=load_sim)
    for s in args.seqs:
        ds, seq = s.split(':')
        R = analyse(loaders[ds](seq))
        arr = R.pop('arrays')
        np.savez(args.out / f'{ds}_{seq}.npz', **arr)
        with open(args.out / f'{ds}_{seq}.yaml', 'w') as f:
            yaml.safe_dump(R, f, sort_keys=False)
        ent = [e for e in R['events'] if e['kind'] == 'entry']
        ext = [e for e in R['events'] if e['kind'] == 'exit']
        print(f"{R['name']}: lag {R['lag']:+.2f} s, {R['n_valid']}/{R['n_epochs']} epochs with a "
              f"solution, {len(R['stretches'])} covered stretches "
              f"({sum(b - a for a, b in R['stretches']):.0f} s), {len(ent)} entries, {len(ext)} exits, "
              f"{len(R['episodes'])} overconfident episodes", flush=True)


if __name__ == '__main__':
    main()
