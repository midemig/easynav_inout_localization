#!/usr/bin/env python3
"""Are the localization sources synchronized? Time offset of each source against the wheel
odometry (the filter's clock) and against the ground truth, from the robot's own manoeuvres:

  turns   cross-correlation of yaw rates (sources with a heading: odometry, IMU/heading source,
          AMCL, LiDAR odometry, ground truth)
  speed   cross-correlation of speed profiles (starts, stops, accelerations): every source with
          positions, also the GNSS (speed from consecutive fixes)
  course  cross-correlation of the course rate (direction of motion) in turns: GNSS against the
          odometry's yaw rate while moving

Convention: lag > 0 means the source is stamped late (its signal at t is the reference's at
t - lag). Sub-sample peak by parabolic interpolation. Also the increment criterion the filter
cares about: the lag that minimizes the variance of |source increment| - |odometry increment|
over 1 s windows (GNSS).

usage: tch_sync.py <data dir (tch_data.py)> <out json> <name> [...]
"""

import json
import sys
from pathlib import Path

import numpy as np

DT = 0.05            # s, analysis grid
MAX_LAG = 2.0        # s


def smooth(x, w):
    k = max(1, int(round(w / DT)))
    return np.convolve(x, np.ones(k) / k, mode='same')


def rate(t, v, grid, w=0.5):
    """Derivative of v(t) on the grid, smoothed over w s (NaN outside t)."""
    g = np.interp(grid, t, v)
    d = np.gradient(g, DT)
    d = smooth(d, w)
    d[(grid < t[0]) | (grid > t[-1])] = np.nan
    return d


def xcorr_lag(ref, x, mask=None):
    """lag (s) maximizing the normalized correlation of x(t) with ref(t - lag)."""
    n = int(MAX_LAG / DT)
    best = []
    m0 = np.isfinite(ref) & np.isfinite(x)
    if mask is not None:
        m0 &= mask
    for k in range(-n, n + 1):
        # x(t) vs ref(t - k*DT)
        if k >= 0:
            a, b, m = x[k:], ref[:len(ref) - k], m0[k:] & m0[:len(m0) - k]
        else:
            a, b, m = x[:k], ref[-k:], m0[:k] & m0[-k:]
        if m.sum() < 200:
            best.append(np.nan)
            continue
        aa, bb = a[m] - a[m].mean(), b[m] - b[m].mean()
        best.append(float(aa @ bb / np.sqrt((aa @ aa) * (bb @ bb) + 1e-12)))
    c = np.array(best)
    if not np.isfinite(c).any():
        return np.nan, np.nan
    i = int(np.nanargmax(c))
    lag = (i - n) * DT
    if 0 < i < len(c) - 1 and np.isfinite(c[i - 1]) and np.isfinite(c[i + 1]):
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den < 0:
            lag += 0.5 * (c[i - 1] - c[i + 1]) / den * DT
    return float(lag), float(c[i])


def speed_series(t, xy, grid, w=0.5):
    vx, vy = rate(t, xy[:, 0], grid, w), rate(t, xy[:, 1], grid, w)
    return np.hypot(vx, vy), np.arctan2(vy, vx)


def analyse(D):
    od, hd, am, gt, gn = D['odom'], D['head'], D['amcl'], D['gt'], D['gnss']
    t0, t1 = max(od[0, 0], gt[0, 0]), min(od[-1, 0], gt[-1, 0])
    grid = np.arange(t0, t1, DT)
    yaw = {'odom': (od[:, 0], np.unwrap(od[:, 3])), 'heading': (hd[:, 0], np.unwrap(hd[:, 1])),
           'amcl': (am[:, 0], np.unwrap(am[:, 3])), 'gt': (gt[:, 0], np.unwrap(gt[:, 3]))}
    pos = {'odom': (od[:, 0], od[:, 1:3]), 'amcl': (am[:, 0], am[:, 1:3]), 'gt': (gt[:, 0], gt[:, 1:3])}
    if 'lidar' in D.files and len(D['lidar']):
        li = D['lidar']
        yaw['lidar'] = (li[:, 0], np.unwrap(li[:, 3]))
        pos['lidar'] = (li[:, 0], li[:, 1:3])
    wr = {k: rate(t, v, grid) for k, (t, v) in yaw.items()}
    sp = {k: speed_series(t, v, grid)[0] for k, (t, v) in pos.items()}
    turning = np.abs(wr['gt']) > 0.05
    out = {}
    for ref in ('odom', 'gt'):
        out[ref] = {}
        for k in wr:
            if k != ref:
                lag, c = xcorr_lag(wr[ref], wr[k])
                out[ref][f'{k}_turns'] = dict(lag=lag, corr=c)
        for k in sp:
            if k != ref:
                lag, c = xcorr_lag(sp[ref], sp[k])
                out[ref][f'{k}_speed'] = dict(lag=lag, corr=c)
        # GNSS: speed and course from consecutive fixes (1-2 Hz), on the grid
        gt_, gxy = gn[:, 0], gn[:, 1:3]
        ok = np.r_[np.diff(gt_) < 1.5, False]
        tm = 0.5 * (gt_[1:] + gt_[:-1])
        dxy = np.diff(gxy, axis=0) / np.diff(gt_)[:, None]
        v = np.hypot(dxy[:, 0], dxy[:, 1])
        course = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        m = ok[:-1] if len(ok) > len(v) else ok
        m = m[:len(v)] & (v < 5.0)
        gsp = np.interp(grid, tm[m], v[m])
        gsp[(grid < tm[m][0]) | (grid > tm[m][-1])] = np.nan
        # no fix nearby: no sample
        near = np.interp(grid, tm[m], np.ones(m.sum()), left=0, right=0)
        k_ = np.searchsorted(tm[m], grid)
        gap = np.minimum(np.abs(tm[m][np.clip(k_, 0, m.sum() - 1)] - grid),
                         np.abs(tm[m][np.clip(k_ - 1, 0, m.sum() - 1)] - grid))
        gsp[gap > 1.0] = np.nan
        lag, c = xcorr_lag(sp[ref], gsp)
        out[ref]['gnss_speed'] = dict(lag=lag, corr=c)
        moving = m & (v > 0.5)
        cr = np.gradient(course[moving], tm[moving]) if moving.sum() > 10 else None
        if cr is not None:
            gcr = np.interp(grid, tm[moving], cr)
            k_ = np.searchsorted(tm[moving], grid)
            gap = np.minimum(np.abs(tm[moving][np.clip(k_, 0, moving.sum() - 1)] - grid),
                             np.abs(tm[moving][np.clip(k_ - 1, 0, moving.sum() - 1)] - grid))
            gcr[gap > 1.0] = np.nan
            refw = wr['odom'] if ref == 'odom' else wr['gt']
            lag, c = xcorr_lag(refw, gcr)
            out[ref]['gnss_course'] = dict(lag=lag, corr=c)
    # Increment criterion: the lag that makes the source's increments over its own epochs agree
    # best with the odometry's (rotated into the map with the true heading, for this analysis)
    for k, (ts, xy) in [('gnss', (gn[:, 0], gn[:, 1:3])), ('amcl', (am[:, 0], am[:, 1:3]))] + \
            ([('lidar', (D['lidar'][:, 0], D['lidar'][:, 1:3]))] if 'lidar' in D.files and len(D['lidar']) else []):
        out['odom'][f'{k}_increment'] = increment_lag(D, ts, xy)
    out['odom']['gnss_velocity_vs_amcl'] = velocity_lag(D, 'amcl')
    out['gt']['gnss_velocity'] = velocity_lag(D, 'gt')
    return out


def velocity_lag(D, ref, hp=30.0):
    """GNSS lag from the absolute residual against a reference (AMCL, or the ground truth for
    the check): a fix stamped late by L sits L*v behind, so the residual's fast part (its slow
    part, the bias, removed with a hp-second moving mean) regresses on the velocity with slope -L.
    Only fixes where the reference is good and the robot moves."""
    gn, od, gt = D['gnss'], D['odom'], D['gt']
    t = gn[:, 0]
    keep = (t > max(od[0, 0], gt[0, 0]) + 2) & (t < min(od[-1, 0], gt[-1, 0]) - 2)
    if ref == 'amcl':
        am = D['amcl']
        keep &= (t > am[0, 0]) & (t < am[-1, 0])
        src = am
    else:
        src = gt
    rx = np.interp(t, src[:, 0], src[:, 1])
    ry = np.interp(t, src[:, 0], src[:, 2])
    ryaw = np.interp(t, src[:, 0], np.unwrap(src[:, 3]))
    lev = D['lever']
    ax = rx + np.cos(ryaw) * lev[0] - np.sin(ryaw) * lev[1]
    ay = ry + np.sin(ryaw) * lev[0] + np.cos(ryaw) * lev[1]
    r = gn[:, 1:3] - np.stack([ax, ay], 1)
    # velocity in the map frame (ground truth's, for both: only its direction and size matter)
    vx = np.interp(t, gt[:, 0], np.gradient(gt[:, 1], gt[:, 0]))
    vy = np.interp(t, gt[:, 0], np.gradient(gt[:, 2], gt[:, 0]))
    good = keep & (np.hypot(r[:, 0], r[:, 1]) < 10) & (np.hypot(vx, vy) > 0.2)
    if ref == 'amcl':
        eam = np.hypot(ax - np.interp(t, gt[:, 0], gt[:, 1]), ay - np.interp(t, gt[:, 0], gt[:, 2]))
        good &= eam < 0.5          # this check only: AMCL healthy (online, AMCL in use)
    if good.sum() < 50:
        return dict(lag=float('nan'), n=int(good.sum()))
    tt, rr, vv = t[good], r[good], np.stack([vx[good], vy[good]], 1)

    def hpass(x):
        out = np.empty_like(x)
        for i in range(len(tt)):
            m = np.abs(tt - tt[i]) < hp / 2
            out[i] = x[i] - x[m].mean(0)
        return out
    rh, vh = hpass(rr), hpass(vv)
    # robust: drop the largest 5 % residuals (multipath jumps)
    e = np.hypot(rh[:, 0], rh[:, 1])
    m = e < np.percentile(e, 95)
    slope = -np.sum(rh[m] * vh[m]) / np.sum(vh[m] * vh[m])
    res = rh[m] + slope * vh[m]
    se = np.sqrt(np.mean(res ** 2) / np.sum(vh[m] * vh[m]))
    return dict(lag=float(slope), se=float(se), n=int(m.sum()))


def increment_lag(D, ts, xy, win=1.0):
    od, gt = D['odom'], D['gt']
    oy, gy = np.unwrap(od[:, 3]), np.unwrap(gt[:, 3])
    # epochs: one sample per window
    sel, last = [], -1e9
    for i, t in enumerate(ts):
        if t >= last + win - 1e-6:
            sel.append(i)
            last = t
    sel = np.array(sel)
    a, b = sel[:-1], sel[1:]
    ok = (ts[b] - ts[a] < 1.6 * win) & (ts[a] > max(od[0, 0], gt[0, 0]) + 2) & (ts[b] < min(od[-1, 0], gt[-1, 0]) - 2)
    a, b = a[ok], b[ok]
    dz = xy[b] - xy[a]

    def odo(t):
        return np.stack([np.interp(t, od[:, 0], od[:, 1]), np.interp(t, od[:, 0], od[:, 2])], 1)
    lags = np.arange(-1.0, 1.0001, 0.02)
    cost = []
    for L in lags:
        ta, tb = ts[a] - L, ts[b] - L
        th = np.interp(ta, gt[:, 0], gy) - np.interp(ta, od[:, 0], oy)
        d = odo(tb) - odo(ta)
        c, s_ = np.cos(th), np.sin(th)
        dm = np.stack([c * d[:, 0] - s_ * d[:, 1], s_ * d[:, 0] + c * d[:, 1]], 1)
        e = np.sum((dz - dm) ** 2, 1)
        moving = np.hypot(d[:, 0], d[:, 1]) > 0.3
        e = e[moving]
        cost.append(np.mean(np.minimum(e, np.percentile(e, 95))))   # trimmed: multipath jumps
    cost = np.array(cost)
    i = int(np.argmin(cost))
    lag = lags[i]
    if 0 < i < len(cost) - 1:
        den = cost[i - 1] - 2 * cost[i] + cost[i + 1]
        if den > 0:
            lag += 0.5 * (cost[i - 1] - cost[i + 1]) / den * 0.02
    return dict(lag=float(lag), corr=float(cost[i] / cost[len(cost) // 2]), cost_at_0=float(cost[len(cost) // 2]),
                cost_min=float(cost[i]))


def main():
    data, outp = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for name in sys.argv[3:]:
        D = np.load(data / f'{name}.npz')
        res[name] = analyse(D)
        r = res[name]
        line = ' '.join(f"{k}:{v['lag']:+.2f}({v.get('corr', v.get('se', float('nan'))):.2f})" for k, v in r['odom'].items())
        print(f'{name:14s} vs odom  {line}')
        line = ' '.join(f"{k}:{v['lag']:+.2f}({v.get('corr', v.get('se', float('nan'))):.2f})" for k, v in r['gt'].items())
        print(f'{"":14s} vs GT    {line}')
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
