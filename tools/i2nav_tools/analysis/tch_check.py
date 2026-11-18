#!/usr/bin/env python3
"""Does the Three-Cornered Hat recover each source's covariance? Checked against the ground truth.

Three flows of horizontal position increments over a lag L, at the GNSS antenna, between GNSS
epochs (the slowest source):
  1 odom   wheel translation rotated with the heading source (IMU / odometry yaw), started from
           the true heading at the window start (its own error only)
  2 amcl   difference of AMCL estimates (interpolated at the epochs)
  3 gnss   difference of fixes
For each source, its true increment error e_i = flow_i - true increment, and:
  - its true increment variance (per axis: trace / 2 of the second moment about zero),
  - the TCH estimate C_i = (S_ij + S_ik - S_jk) / 2 with S the pairwise second moments, over the
    whole run and over rolling windows of N = 30 non-overlapping increments (as the proposal),
    and the share of rolling estimates with a negative eigenvalue (clamped by the proposal),
  - the cross-correlation of the errors (TCH assumes none),
  - its true absolute error variance, against the proposal's conversion R = C(1 s) / 2.
Only epochs with all three and a moving robot (odometry >= 0.15 m); 'healthy' = AMCL error < 1 m
and GNSS error < 5 m (where the proposal runs the TCH).

usage: tch_check.py <data dir (tch_data.py)> <out dir> <name> [...]
"""

import json
import sys
from pathlib import Path

import numpy as np

LAGS = (1, 2, 5, 10, 20, 40)
N_ROLL = 30


def rot(th, v):
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


class Replay:
    def __init__(self, path):
        D = np.load(path)
        self.D = D
        self.lever = D['lever']
        od, hd, am, gt = D['odom'], D['head'], D['amcl'], D['gt']
        self.od_t, self.od_xy = od[:, 0], od[:, 1:3]
        self.od_yaw = np.unwrap(od[:, 3])
        self.hd_t, self.hd_yaw = hd[:, 0], np.unwrap(hd[:, 1])
        self.am_t, self.am_xy, self.am_yaw = am[:, 0], am[:, 1:3], np.unwrap(am[:, 3])
        self.gt_t, self.gt_xy, self.gt_yaw = gt[:, 0], gt[:, 1:3], np.unwrap(gt[:, 3])
        g = D['gnss']
        self.fx_t, self.fx_xy = g[:, 0], g[:, 1:3]

    def interp(self, t, ts, v):
        return np.stack([np.interp(t, ts, v[:, k]) for k in range(v.shape[1])], -1) if v.ndim == 2 \
            else np.interp(t, ts, v)

    def antenna(self, xy, yaw):
        return xy + rot(yaw, np.broadcast_to(self.lever, xy.shape))

    def gt_ant(self, t):
        return self.antenna(self.interp(t, self.gt_t, self.gt_xy), self.interp(t, self.gt_t, self.gt_yaw))

    def amcl_ant(self, t):
        return self.antenna(self.interp(t, self.am_t, self.am_xy), self.interp(t, self.am_t, self.am_yaw))

    def amcl_gap(self, t):
        k = np.clip(np.searchsorted(self.am_t, t), 1, len(self.am_t) - 1)
        return np.minimum(np.abs(self.am_t[k] - t), np.abs(self.am_t[k - 1] - t))

    def odom_flow(self, ta, tb, th0):
        """Wheel translation between ta and tb rotated with the heading source from th0, at the
        antenna; and the distance travelled."""
        out, dist = np.zeros((len(ta), 2)), np.zeros(len(ta))
        for n, (a, b) in enumerate(zip(ta, tb)):
            i, j = np.searchsorted(self.od_t, [a, b])
            ts = np.r_[a, self.od_t[i:j], b]
            xy = self.interp(ts, self.od_t, self.od_xy)
            yw = np.interp(ts, self.od_t, self.od_yaw)
            body = rot(-yw[:-1], np.diff(xy, axis=0))
            hm = np.interp(0.5 * (ts[1:] + ts[:-1]), self.hd_t, self.hd_yaw) - np.interp(a, self.hd_t, self.hd_yaw)
            d = rot(th0[n] + hm, body).sum(0)
            th1 = th0[n] + np.interp(b, self.hd_t, self.hd_yaw) - np.interp(a, self.hd_t, self.hd_yaw)
            out[n] = d + rot(th1, self.lever) - rot(th0[n], self.lever)
            dist[n] = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        return out, dist


def pairs(t, L, tol=0.3):
    j = np.searchsorted(t, t + L)
    out = []
    for i in range(len(t)):
        best = None
        for k in (j[i] - 1, j[i]):
            if 0 <= k < len(t) and k > i and abs(t[k] - t[i] - L) < tol:
                if best is None or abs(t[k] - t[i] - L) < abs(t[best] - t[i] - L):
                    best = k
        if best is not None:
            out.append((i, best))
    return np.array(out, int).reshape(-1, 2)


def tch(d12, d13, d23, center=False):
    S = []
    for d in (d12, d13, d23):
        if center:
            d = d - d.mean(0)
        S.append(d.T @ d / max(len(d) - (1 if center else 0), 1))
    S12, S13, S23 = S
    return 0.5 * (S12 + S13 - S23), 0.5 * (S12 + S23 - S13), 0.5 * (S13 + S23 - S12)


def m2(e):
    return e.T @ e / len(e)


def per_axis(C):
    return float(np.trace(C) / 2)


def analyse(R, L, healthy_only):
    p = pairs(R.fx_t, L)
    if not len(p):
        return None
    ta, tb = R.fx_t[p[:, 0]], R.fx_t[p[:, 1]]
    ok = (R.amcl_gap(ta) < 0.6) & (R.amcl_gap(tb) < 0.6)
    ta, tb, p = ta[ok], tb[ok], p[ok]
    th0 = np.interp(ta, R.gt_t, R.gt_yaw)
    f1, dist = R.odom_flow(ta, tb, th0)
    f2 = R.amcl_ant(tb) - R.amcl_ant(ta)
    f3 = R.fx_xy[p[:, 1]] - R.fx_xy[p[:, 0]]
    tru = R.gt_ant(tb) - R.gt_ant(ta)
    mov = dist >= 0.15
    ea = np.linalg.norm(R.amcl_ant(ta) - R.gt_ant(ta), axis=1)
    eg = np.linalg.norm(R.fx_xy[p[:, 0]] - R.gt_ant(ta), axis=1)
    keep = mov & ((ea < 1.0) & (eg < 5.0) if healthy_only else True)
    if keep.sum() < 2 * N_ROLL:
        return None
    f1, f2, f3, tru, ta = f1[keep], f2[keep], f3[keep], tru[keep], ta[keep]
    e = [f1 - tru, f2 - tru, f3 - tru]
    true_C = [m2(x) for x in e]
    est = tch(f1 - f2, f1 - f3, f2 - f3)
    est_c = tch(f1 - f2, f1 - f3, f2 - f3, center=True)
    cross = {}
    for (a, b), nm in zip(((0, 1), (0, 2), (1, 2)), ('odom_amcl', 'odom_gnss', 'amcl_gnss')):
        cab = e[a].T @ e[b] / len(e[a])
        cross[nm] = float(np.trace(cab) / np.sqrt(np.trace(true_C[a]) * np.trace(true_C[b])))
    # rolling, non-overlapping increments (step >= L)
    sel, last = [], -1e9
    for i, t in enumerate(ta):
        if t >= last + L - 1e-6:
            sel.append(i)
            last = t
    sel = np.array(sel)
    roll_rel, roll_neg = [[], [], []], [0, 0, 0]
    n_roll = 0
    for s in range(0, len(sel) - N_ROLL + 1, max(N_ROLL // 3, 1)):
        w = sel[s:s + N_ROLL]
        C = tch(f1[w] - f2[w], f1[w] - f3[w], f2[w] - f3[w], center=True)
        n_roll += 1
        for k in range(3):
            tv = per_axis(m2(e[k][w] - e[k][w].mean(0)))
            roll_rel[k].append(abs(per_axis(C[k]) - tv) / max(tv, 1e-9))
            roll_neg[k] += int(np.linalg.eigvalsh(0.5 * (C[k] + C[k].T)).min() < 0)
    # absolute errors at the window starts (AMCL, GNSS)
    abs_amcl = np.linalg.norm(R.amcl_ant(ta) - R.gt_ant(ta), axis=1)
    abs_gnss_v = R.fx_xy[p[keep][:, 0]] - R.gt_ant(ta)
    names = ('odom', 'amcl', 'gnss')
    out = dict(lag=L, n=int(keep.sum()), n_roll=n_roll, cross=cross)
    for k, nm in enumerate(names):
        out[nm] = dict(true=per_axis(true_C[k]), tch=per_axis(est[k]), tch_centered=per_axis(est_c[k]),
                       roll_rel_med=float(np.median(roll_rel[k])) if roll_rel[k] else float('nan'),
                       roll_neg=roll_neg[k] / max(n_roll, 1))
    out['amcl']['abs'] = float(np.mean(abs_amcl ** 2) / 2)
    out['gnss']['abs'] = float(np.mean(np.sum(abs_gnss_v ** 2, 1)) / 2)
    return out


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name in sys.argv[3:]:
        R = Replay(data / f'{name}.npz')
        res[name] = {}
        for healthy in (True, False):
            key = 'healthy' if healthy else 'all'
            res[name][key] = [r for r in (analyse(R, L, healthy) for L in LAGS) if r]
        print(f'\n== {name}  (per-axis variances, m^2; healthy epochs)')
        print(f'{"L":>3} {"n":>5} | {"odom true":>9} {"tch":>9} {"relN30":>6} {"neg":>4} | '
              f'{"amcl true":>9} {"tch":>8} {"relN30":>6} {"neg":>4} | {"gnss true":>9} {"tch":>8} '
              f'{"relN30":>6} | {"rho12":>5} {"rho13":>5} {"rho23":>5}')
        for r in res[name]['healthy']:
            o, a, g = r['odom'], r['amcl'], r['gnss']
            print(f'{r["lag"]:>3} {r["n"]:>5} | {o["true"]:9.2e} {o["tch"]:9.2e} {o["roll_rel_med"]:6.2f} '
                  f'{o["roll_neg"]:4.2f} | {a["true"]:9.2e} {a["tch"]:8.2e} {a["roll_rel_med"]:6.2f} '
                  f'{a["roll_neg"]:4.2f} | {g["true"]:9.2e} {g["tch"]:8.2e} {g["roll_rel_med"]:6.2f} | '
                  f'{r["cross"]["odom_amcl"]:5.2f} {r["cross"]["odom_gnss"]:5.2f} {r["cross"]["amcl_gnss"]:5.2f}')
        h = res[name]['healthy']
        if h and h[0]['lag'] == 1:
            a, g = h[0]['amcl'], h[0]['gnss']
            print(f'   proposal R = C(1 s)/2: AMCL {a["tch"] / 2:.2e} vs true abs {a["abs"]:.2e} '
                  f'(x{a["abs"] / max(a["tch"] / 2, 1e-12):.0f}); GNSS {g["tch"] / 2:.2e} vs true abs '
                  f'{g["abs"]:.2e} (x{g["abs"] / max(g["tch"] / 2, 1e-12):.0f})')
    json.dump(res, open(out / 'tch_check.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
