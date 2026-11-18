#!/usr/bin/env python3
"""What TchFilter estimates, against the ground truth (replays of tch_replay_all.sh):
GNSS session and multipath biases (the true error split into its 300 s centered mean and the
rest), multipath deviation and time constant (fitted to the true error's variogram), white noise,
time offset; the wheels' distance and turn scale errors and their increment covariance
(longitudinal, lateral, yaw over the filter's epochs).

usage: tch_estimates.py <data dir> <replay dir> <out json> <name> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def true_gnss(D):
    gn, gt, lev = D['gnss'], D['gt'], D['lever']
    t = gn[:, 0]
    k = (t > gt[0, 0]) & (t < gt[-1, 0])
    t = t[k]
    yaw = np.interp(t, gt[:, 0], np.unwrap(gt[:, 3]))
    ant = np.stack([np.interp(t, gt[:, 0], gt[:, 1]) + np.cos(yaw) * lev[0] - np.sin(yaw) * lev[1],
                    np.interp(t, gt[:, 0], gt[:, 2]) + np.sin(yaw) * lev[0] + np.cos(yaw) * lev[1]], 1)
    e = gn[k, 1:3] - ant
    ok = np.hypot(e[:, 0], e[:, 1]) < 15
    t, e, sig = t[ok], e[ok], gn[k, 3:5][ok]
    ses = np.stack([[e[np.abs(t - ti) < 150, c].mean() for ti in t] for c in (0, 1)], 1)
    return t, e, ses, e - ses, sig


def variogram_fit(t, e):
    lags = [1, 2, 4, 8, 16, 32, 64, 128]
    g = []
    for L in lags:
        j = np.searchsorted(t, t + L)
        m = (j < len(t))
        jj = np.clip(j, 0, len(t) - 1)
        m &= np.abs(t[jj] - t - L) < max(0.3, 0.1 * L)
        g.append(0.25 * np.mean(np.sum((e[jj[m]] - e[m]) ** 2, 1)))
    g = np.array(g)
    best = None
    for tau in 3 * 40 ** (np.arange(30) / 29):
        A = np.stack([np.ones(len(lags)), 1 - np.exp(-np.array(lags) / tau), 0.5 * np.array(lags)], 1)
        W = 1 / g ** 2
        sol = np.linalg.lstsq(A * np.sqrt(W)[:, None], g * np.sqrt(W), rcond=None)[0]
        sol = np.maximum(sol, 0)
        r = np.sum(W * (A @ sol - g) ** 2)
        if best is None or r < best[0]:
            best = (r, tau, sol)
    return dict(white=float(np.sqrt(best[2][0])), mp_sigma=float(np.sqrt(best[2][1])), tau=float(best[1]),
                drift=float(best[2][2]), gamma=g.tolist())


def main():
    data, rep, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {}
    for name in sys.argv[4:]:
        D = np.load(data / f'{name}.npz')
        p = np.genfromtxt(rep / f'{name}_pose.csv', delimiter=',', names=True)
        e = np.genfromtxt(rep / f'{name}_epochs.csv', delimiter=',', names=True)
        t, err, ses, mp, sig = true_gnss(D)
        est_s = np.stack([np.interp(t, p['t'], p['bsx']), np.interp(t, p['t'], p['bsy'])], 1)
        est_m = np.stack([np.interp(t, p['t'], p['bmx']), np.interp(t, p['t'], p['bmy'])], 1)
        amcl_on = np.interp(t, p['t'], (p['amcl_status'] == 0).astype(float)) > 0.5
        open_ = np.hypot(sig[:, 0], sig[:, 1]) < 4.0
        r = dict(n=int(len(t)))
        for lab, m in (('amcl_on', amcl_on & open_), ('amcl_off', ~amcl_on & open_)):
            if m.sum() < 20:
                continue
            rmse = lambda a, b: float(np.sqrt(np.mean(np.sum((a[m] - b[m]) ** 2, 1))))  # noqa: E731
            r[lab] = dict(n=int(m.sum()), true_session=float(np.sqrt(np.mean(np.sum(ses[m] ** 2, 1)))),
                          true_mp=float(np.sqrt(np.mean(np.sum(mp[m] ** 2, 1)))),
                          err_session=rmse(est_s, ses), err_mp=rmse(est_m, mp),
                          err_total=rmse(est_s + est_m, err),
                          err_session_only=rmse(est_s, err), raw=float(np.sqrt(np.mean(np.sum(err[m] ** 2, 1)))))
        r['true_variogram'] = variogram_fit(t[open_], err[open_])
        last = e[-1]
        r['estimated'] = dict(white=float(last['white']), mp_sigma=float(last['mp_sigma']),
                              tau=float(last['mp_tau']), drift=float(last['session_drift']),
                              lag=float(last['lag_est']), lag_se=float(last['lag_se']),
                              scale=float(p['scale'][-1]), rot_scale=float(p['rot_scale'][-1]))
        for k in ('C_wheels_long', 'C_wheels_lat', 'C_wheels_yaw', 'res_wheels'):
            r['estimated'][k] = float(np.median(e[k][len(e) // 2:]))
        res[name] = r
        print(f'== {name}')
        for lab in ('amcl_on', 'amcl_off'):
            if lab in r:
                x = r[lab]
                print(f"  {lab:8s} n={x['n']:4d} raw GNSS {x['raw']:.2f} | true session {x['true_session']:.2f} multipath {x['true_mp']:.2f} | "
                      f"est. error: session {x['err_session']:.2f} multipath {x['err_mp']:.2f} total bias {x['err_total']:.2f} (session only {x['err_session_only']:.2f})")
        tv, es = r['true_variogram'], r['estimated']
        print(f"  variogram true: white {tv['white']:.2f} mp {tv['mp_sigma']:.2f} tau {tv['tau']:.0f} drift {tv['drift']:.1e} | estimated: white {es['white']:.2f} mp {es['mp_sigma']:.2f} tau {es['tau']:.0f} drift {es['drift']:.1e}")
        print(f"  lag {es['lag']:+.3f}±{es['lag_se']:.3f}  scale {es['scale']:+.4f} rot {es['rot_scale']:+.4f}  C_wheels long {es['C_wheels_long']:.1e} lat {es['C_wheels_lat']:.1e} yaw {es['C_wheels_yaw']:.1e} resolved {es['res_wheels']:.2f}")
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
