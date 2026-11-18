#!/usr/bin/env python3
"""How smooth a localizer's output is where its sources change (indoor <-> outdoor), for the
online runs evaluated by tch_online.py (any method: <run>_pose.csv and <run>.npz).

The localization's correction is what it moves the robot beyond the odometry: over a lag (1 s),
correction(t) = | pose(t) - pose(t - lag) (+) odometry increment |. A source change with a wrong
bias shows as a large correction (a jump) and as a step in the error against the ground truth.

Per run: the fraction of the ground truth it covers (flagged under 97 %: a recording that
stopped early), the error (RMS, p95, max), the correction (p99, max, time over 0.3 m in 1 s) over the
run, and at each transition of the antenna's cover (the ground truth's label, entries and exits)
within [-before, +after] s: largest correction and error. With the arbiter's status
(<run>_status.npy) also the changes of the set of absolute sources fused.

usage: arb_transitions.py <dir> <out.json> <run> [...]     (dir: tch_online.py's out dir)
"""

import json
import sys
from pathlib import Path

import numpy as np

LAG = 1.0
BEFORE, AFTER = 5.0, 15.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def interp_pose(t, tr):
    """(x, y, yaw) of track tr (t, x, y, yaw) at times t."""
    return np.stack([np.interp(t, tr[:, 0], tr[:, 1]), np.interp(t, tr[:, 0], tr[:, 2]),
                     np.interp(t, tr[:, 0], np.unwrap(tr[:, 3]))], 1)


def correction(t, pose, odom, lag=LAG):
    """What the localization moved the robot beyond the odometry between t - lag and t (m)."""
    p1, p0 = interp_pose(t, pose), interp_pose(t - lag, pose)
    o1, o0 = interp_pose(t, odom), interp_pose(t - lag, odom)
    # The odometry's increment in its own frame at t - lag, applied to the pose at t - lag
    d = o1[:, :2] - o0[:, :2]
    c, s = np.cos(-o0[:, 2]), np.sin(-o0[:, 2])
    body = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)
    c, s = np.cos(p0[:, 2]), np.sin(p0[:, 2])
    pred = p0[:, :2] + np.stack([c * body[:, 0] - s * body[:, 1],
                                 s * body[:, 0] + c * body[:, 1]], 1)
    return np.hypot(*(p1[:, :2] - pred).T)


def analyse(d, run):
    D = np.load(d / f'{run}.npz')
    P = np.loadtxt(d / f'{run}_pose.csv', delimiter=',', skiprows=1)
    pose, gt, odom = P[:, :4], D['gt'], D['odom']
    t = np.arange(max(gt[0, 0], pose[0, 0], odom[0, 0]) + LAG + 1.0,
                  min(gt[-1, 0], pose[-1, 0], odom[-1, 0]) - 1.0, 0.1)
    err = np.hypot(*(interp_pose(t, pose)[:, :2] - interp_pose(t, gt)[:, :2]).T)
    cor = correction(t, pose, odom)
    cov = np.interp(t, D['covered'][:, 0], D['covered'][:, 1]) > 0.5
    # A run whose recording stopped early (the recorder can die or hang) covers part of the ground
    # truth only: flagged, its numbers are not comparable
    cover = (t[-1] - t[0]) / (gt[-1, 0] - gt[0, 0])
    out = dict(cover=float(cover), rms=float(np.sqrt(np.mean(err ** 2))), p95=float(np.percentile(err, 95)),
               max=float(err.max()), cor_p99=float(np.percentile(cor, 99)),
               cor_max=float(cor.max()), cor_over=float(0.1 * np.sum(cor > 0.3)),
               duration=float(t[-1] - t[0]), transitions=[])
    events = [(t[i], 'entry' if cov[i] else 'exit') for i in np.flatnonzero(np.diff(cov)) + 1]
    st_path = d / f'{run}_status.npy'
    if st_path.exists():
        st = np.load(st_path)
        ns = (st.shape[1] - 16) // 18
        fused = np.stack([st[:, 16 + 18 * k + 3] for k in range(ns)], 1) > 0.5
        ch = np.flatnonzero(np.any(fused[1:] != fused[:-1], 1)) + 1
        last = -1e9
        for i in ch:
            if st[i, 0] - last > 5.0 and t[0] < st[i, 0] < t[-1]:
                events.append((st[i, 0], 'sources ' + ''.join(str(int(f)) for f in fused[i])))
            last = st[i, 0]
    for te, kind in sorted(events):
        w = (t >= te - BEFORE) & (t <= te + AFTER)
        b = (t >= te - BEFORE) & (t < te)
        if not w.any() or not b.any():
            continue
        out['transitions'].append(dict(t=float(te - t[0]), kind=kind,
                                       cor_max=float(cor[w].max()), err_before=float(err[b].mean()),
                                       err_max=float(err[w].max())))
    return out


def main():
    d, res = Path(sys.argv[1]), {}
    print(f"{'run':24s} {'rms':>5s} {'p95':>5s} {'max':>5s} | correction in 1 s: {'p99':>5s} "
          f"{'max':>5s} {'>0.3m':>6s} | cover transitions: n, worst correction, worst error")
    for run in sys.argv[3:]:
        try:
            r = analyse(d, run)
        except FileNotFoundError as e:
            print(f'{run}: {e}')
            continue
        res[run] = r
        tr = [x for x in r['transitions'] if x['kind'] in ('entry', 'exit')]
        wc = max((x['cor_max'] for x in tr), default=float('nan'))
        we = max((x['err_max'] for x in tr), default=float('nan'))
        print(f"{run:24s} {r['rms']:5.2f} {r['p95']:5.2f} {r['max']:5.2f} | {'':18s} "
              f"{r['cor_p99']:5.2f} {r['cor_max']:5.2f} {r['cor_over']:5.1f}s | "
              f"{len(tr):2d} {wc:5.2f} {we:5.2f}" + ('' if r['cover'] >= 0.97 else
                                                    f"   SHORT: {100 * r['cover']:.0f}% of the ground truth"))
    json.dump(res, open(sys.argv[2], 'w'), indent=1)


if __name__ == '__main__':
    main()
