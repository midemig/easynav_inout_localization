#!/usr/bin/env python3
"""Accuracy of the TCH localizer against the ground truth, with the same inputs' baselines.

For every replay (tch_replay on tch_data.py's inputs) or online run, on a 10 Hz grid:
  tch      the localizer's output (base_footprint, map frame)
  amcl     AMCL alone (as recorded)
  hybrid   HybridLocalizer in the recorded run
  gnss     the raw fixes (antenna against the true antenna, at the fixes)
position error: RMS, median, p95, max, share of time over 1 and 2 m, overall, under a roof and in
the open; the TCH output's consistency (NEES of its covariance, 2 dof); and how it judged AMCL
(share of time AMCL in use while its true error is over 1 m / under 0.5 m).

usage: tch_eval.py <data dir> <replay dir> <out json> <name>[:<replay name>] [...]
"""

import json
import sys
from pathlib import Path

import numpy as np


def stats(e):
    e = e[np.isfinite(e)]
    if not len(e):
        return None
    return dict(n=int(len(e)), rms=float(np.sqrt(np.mean(e ** 2))), med=float(np.median(e)),
                p95=float(np.percentile(e, 95)), max=float(e.max()), over1=float(np.mean(e > 1.0)),
                over2=float(np.mean(e > 2.0)))


def interp_xy(t, tr):
    if len(tr) < 2:
        return np.full((len(t), 2), np.nan)
    out = np.stack([np.interp(t, tr[:, 0], tr[:, 1]), np.interp(t, tr[:, 0], tr[:, 2])], 1)
    # no estimate far from the trajectory's samples
    k = np.clip(np.searchsorted(tr[:, 0], t), 1, len(tr) - 1)
    gap = np.minimum(np.abs(tr[k, 0] - t), np.abs(tr[k - 1, 0] - t))
    out[(gap > 1.0) | (t < tr[0, 0]) | (t > tr[-1, 0])] = np.nan
    return out


def evaluate(D, pose, ep):
    gt = D['gt']
    t = np.arange(max(gt[0, 0], pose['t'][0]) + 1.0, min(gt[-1, 0], pose['t'][-1]) - 1.0, 0.1)
    g = np.stack([np.interp(t, gt[:, 0], gt[:, 1]), np.interp(t, gt[:, 0], gt[:, 2])], 1)
    cov = np.interp(t, D['covered'][:, 0], D['covered'][:, 1]) > 0.5
    tr = np.stack([pose['t'], pose['x'], pose['y']], 1)
    est = {'tch': interp_xy(t, tr), 'amcl': interp_xy(t, D['amcl'][:, :3])}
    if 'hybrid' in D.files and len(D['hybrid']):
        est['hybrid'] = interp_xy(t, D['hybrid'][:, :3])
    out = {}
    for k, xy in est.items():
        e = np.linalg.norm(xy - g, axis=1)
        out[k] = dict(all=stats(e), covered=stats(e[cov]), open=stats(e[~cov]))
    # GNSS at its fixes (antenna)
    gn = D['gnss']
    lev = D['lever']
    gy = np.interp(gn[:, 0], gt[:, 0], np.unwrap(gt[:, 3]))
    ga = np.stack([np.interp(gn[:, 0], gt[:, 0], gt[:, 1]) + np.cos(gy) * lev[0] - np.sin(gy) * lev[1],
                   np.interp(gn[:, 0], gt[:, 0], gt[:, 2]) + np.sin(gy) * lev[0] + np.cos(gy) * lev[1]], 1)
    inside = (gn[:, 0] > gt[0, 0]) & (gn[:, 0] < gt[-1, 0])
    eg = np.linalg.norm(gn[inside, 1:3] - ga[inside], axis=1)
    cg = np.interp(gn[inside, 0], D['covered'][:, 0], D['covered'][:, 1]) > 0.5
    out['gnss'] = dict(all=stats(eg), covered=stats(eg[cg]), open=stats(eg[~cg]),
                       availability=float(inside.sum() / max(len(t) / 10.0, 1)))
    # Consistency of the TCH output's covariance
    P = np.stack([np.interp(t, pose['t'], pose[k]) for k in ('pxx', 'pxy', 'pyy')], 1)
    e = est['tch'] - g
    det = P[:, 0] * P[:, 2] - P[:, 1] ** 2
    nees = (P[:, 2] * e[:, 0] ** 2 - 2 * P[:, 1] * e[:, 0] * e[:, 1] + P[:, 0] * e[:, 1] ** 2) / det
    m = np.isfinite(nees)
    out['nees'] = dict(med=float(np.median(nees[m])), mean=float(np.mean(np.minimum(nees[m], 1e3))),
                       over99=float(np.mean(nees[m] > 9.21)),
                       sigma_med=float(np.median(np.sqrt(0.5 * (P[m, 0] + P[m, 2])))))
    # How AMCL was judged: in use (active) while truly bad / good
    act = np.interp(t, pose['t'], (pose['amcl_status'] == 0).astype(float)) > 0.5
    gact = np.interp(t, pose['t'], (pose['gnss_status'] == 0).astype(float)) > 0.5
    ea = np.linalg.norm(est['amcl'] - g, axis=1)
    bad, good = ea > 1.0, ea < 0.5
    out['amcl_judge'] = dict(bad_share=float(np.mean(bad)), used_when_bad=float(np.mean(act[bad])) if bad.any() else None,
                             used_when_good=float(np.mean(act[good])) if good.any() else None)
    out['gnss_active'] = float(np.mean(gact))
    out['duration'] = float(t[-1] - t[0])
    return out


def load_pose(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def main():
    data, rep, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {}
    for arg in sys.argv[4:]:
        name, rname = (arg.split(':') + [None])[:2]
        rname = rname or name
        D = np.load(data / f'{name}.npz')
        pose = load_pose(rep / f'{rname}_pose.csv')
        ep = load_pose(rep / f'{rname}_epochs.csv') if (rep / f'{rname}_epochs.csv').exists() else None
        r = evaluate(D, pose, ep)
        res[rname] = r
        f = lambda s: '   -   ' if s is None else f'{s["rms"]:5.2f}/{s["p95"]:5.2f}'  # noqa: E731
        print(f'{rname:22s} RMS/p95 all | covered | open   tch {f(r["tch"]["all"])} {f(r["tch"]["covered"])} '
              f'{f(r["tch"]["open"])}  amcl {f(r["amcl"]["all"])}  hyb {f(r.get("hybrid", {}).get("all"))}  '
              f'gnss {f(r["gnss"]["all"])}  NEES med {r["nees"]["med"]:.2f} >99% {r["nees"]["over99"]:.2f}  '
              f'AMCL used bad/good {r["amcl_judge"]["used_when_bad"] if r["amcl_judge"]["used_when_bad"] is not None else float("nan"):.2f}/'
              f'{r["amcl_judge"]["used_when_good"] if r["amcl_judge"]["used_when_good"] is not None else float("nan"):.2f}  GNSS act {r["gnss_active"]:.2f}')
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
