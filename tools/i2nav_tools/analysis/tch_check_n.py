#!/usr/bin/env python3
"""N-cornered hat on body-frame increments (longitudinal, lateral, yaw), against the ground truth.

Sources: wheels (odometry translation + its heading source), lidar (light LiDAR odometry), amcl,
gnss (no yaw). Increments over windows of L s between GNSS epochs, expressed in the robot frame at
the window start (true heading, for this check). With N sources and P = N(N-1)/2 pairs, the pair
second moments S_ij = C_i + C_j - 2 X_ij are solved by weighted least squares (weights 1/S_ij^2,
the sampling variance of a second moment) for the C_i and, with the spare equations, the cross
term X_wheels,amcl (AMCL predicts with the wheel odometry: are their errors correlated?).

Prints, per component and lag: true variance of each source's increment error, the N-hat
estimate with and without the cross term, the 3-hat estimate without the LiDAR (the previous
situation), the true and estimated correlation wheels-AMCL, and the rolling N=30 relative error.

usage: tch_check_n.py <data dir> <out json> <name> [...]
"""

import json
import sys
from pathlib import Path

import numpy as np

COMP = ('long', 'lat', 'yaw')


def body_increments(tr, a, b, yaw_ref):
    """tr: (t, x, y, yaw): increment between a and b in the frame of heading yaw_ref(a)."""
    xa, ya = np.interp(a, tr[:, 0], tr[:, 1]), np.interp(a, tr[:, 0], tr[:, 2])
    xb, yb = np.interp(b, tr[:, 0], tr[:, 1]), np.interp(b, tr[:, 0], tr[:, 2])
    dx, dy = xb - xa, yb - ya
    c, s = np.cos(yaw_ref), np.sin(yaw_ref)
    out = np.stack([c * dx + s * dy, -s * dx + c * dy, np.zeros_like(dx)], 1)
    if tr.shape[1] > 3:
        yy = np.unwrap(tr[:, 3])
        out[:, 2] = np.interp(b, tr[:, 0], yy) - np.interp(a, tr[:, 0], yy)
    return out


def own_frame_increments(tr, a, b, yaw_ref):
    """A relative source: its own increment in its own frame at a, re-expressed with the true
    heading change only through yaw (its frame is its own)."""
    yy = np.unwrap(tr[:, 3])
    th = np.interp(a, tr[:, 0], yy)
    xa, ya = np.interp(a, tr[:, 0], tr[:, 1]), np.interp(a, tr[:, 0], tr[:, 2])
    xb, yb = np.interp(b, tr[:, 0], tr[:, 1]), np.interp(b, tr[:, 0], tr[:, 2])
    dx, dy = xb - xa, yb - ya
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * dx + s * dy, -s * dx + c * dy,
                     np.interp(b, tr[:, 0], yy) - np.interp(a, tr[:, 0], yy)], 1)


def solve_hat(S, names, cross=()):
    """S: {(i, j): second moment}; unknowns C_i (+ X for pairs in cross). Weighted LS."""
    unk = list(names) + [f'X:{p[0]}-{p[1]}' for p in cross]
    rows, rhs, w = [], [], []
    for (i, j), v in S.items():
        r = np.zeros(len(unk))
        r[unk.index(i)] = 1
        r[unk.index(j)] = 1
        if (i, j) in cross or (j, i) in cross:
            k = unk.index(f'X:{i}-{j}' if (i, j) in cross else f'X:{j}-{i}')
            r[k] = -2
        rows.append(r)
        rhs.append(v)
        w.append(1.0 / max(v, 1e-12))
    A, y, W = np.array(rows), np.array(rhs), np.array(w)
    if np.linalg.matrix_rank(A) < len(unk):
        return {u: np.nan for u in unk}
    sol = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)[0]
    return dict(zip(unk, sol))


def analyse(D, L):
    gt, od, hd, am, gn = D['gt'], D['odom'], D['head'], D['amcl'], D['gnss']
    li = D['lidar']
    lev = D['lever']
    # windows at GNSS epochs, non-overlapping, about L s
    t = gn[:, 0]
    sel, last = [], -1e9
    for i, ti in enumerate(t):
        if ti >= last + L - 1e-6:
            sel.append(i)
            last = ti
    sel = np.array(sel)
    a, b = t[sel[:-1]], t[sel[1:]]
    ok = (b - a < 1.6 * L) & (a > max(gt[0, 0], od[0, 0], am[0, 0], li[0, 0]) + 1) & \
        (b < min(gt[-1, 0], od[-1, 0], am[-1, 0], li[-1, 0]) - 1)
    ia, ib = sel[:-1][ok], sel[1:][ok]
    a, b = a[ok], b[ok]
    gy = np.unwrap(gt[:, 3])
    th = np.interp(a, gt[:, 0], gy)
    true = body_increments(gt, a, b, th)
    # wheels: translation from the odometry, heading from the heading source
    wheels = own_frame_increments(od, a, b, th)
    hy = np.unwrap(hd[:, 1])
    wheels[:, 2] = np.interp(b, hd[:, 0], hy) - np.interp(a, hd[:, 0], hy)
    lidar = own_frame_increments(li, a, b, th)
    amcl = body_increments(am, a, b, th)
    # GNSS at the base: antenna minus the lever with the true heading (this check only)
    ga = gn[ia, 1:3] - np.stack([np.cos(th) * lev[0] - np.sin(th) * lev[1],
                                 np.sin(th) * lev[0] + np.cos(th) * lev[1]], 1)
    thb = np.interp(b, gt[:, 0], gy)
    gb = gn[ib, 1:3] - np.stack([np.cos(thb) * lev[0] - np.sin(thb) * lev[1],
                                 np.sin(thb) * lev[0] + np.cos(thb) * lev[1]], 1)
    d = gb - ga
    c, s = np.cos(th), np.sin(th)
    gnss = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], np.full(len(a), np.nan)], 1)
    # healthy windows (as the filter would after its fault tests): AMCL and GNSS sane, moving
    ea = np.hypot(np.interp(a, am[:, 0], am[:, 1]) - np.interp(a, gt[:, 0], gt[:, 1]),
                  np.interp(a, am[:, 0], am[:, 2]) - np.interp(a, gt[:, 0], gt[:, 2]))
    eg = np.hypot(*(gn[ia, 1:3] - np.stack([np.interp(a, gt[:, 0], gt[:, 1]), np.interp(a, gt[:, 0], gt[:, 2])], 1)).T)
    mov = np.hypot(true[:, 0], true[:, 1]) > 0.15 * L
    el = np.abs(lidar - true)
    keep = mov & (ea < 1.0) & (eg < 5.0) & (el[:, 0] < 1.0) & (el[:, 1] < 1.0)
    src = dict(wheels=wheels[keep], lidar=lidar[keep], amcl=amcl[keep], gnss=gnss[keep])
    tru = true[keep]
    err = {k: v - tru for k, v in src.items()}
    out = dict(n=int(keep.sum()), lag=L)
    for ci, comp in enumerate(COMP):
        names = [k for k in src if np.isfinite(src[k][:, ci]).all()]
        S = {}
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                i, j = names[x], names[y]
                dd = src[i][:, ci] - src[j][:, ci]
                S[(i, j)] = float(np.mean(dd ** 2))
        res = dict(true={k: float(np.mean(err[k][:, ci] ** 2)) for k in names})
        res['hat'] = solve_hat(S, names)
        if 'amcl' in names and len(names) >= 4:
            res['hat_cross'] = solve_hat(S, names, cross=[('wheels', 'amcl')])
        three = [k for k in names if k != 'lidar']
        if len(three) >= 3:
            res['hat3'] = solve_hat({p: v for p, v in S.items() if 'lidar' not in p}, three)
        xw = float(np.mean(err['wheels'][:, ci] * err['amcl'][:, ci]))
        res['rho_wheels_amcl'] = xw / np.sqrt(res['true']['wheels'] * res['true']['amcl'])
        # rolling, N = 30
        rel = {k: [] for k in names}
        rel3 = {k: [] for k in three}
        n = len(tru)
        for s0 in range(0, n - 30, 10):
            sl = slice(s0, s0 + 30)
            Sw = {}
            for x in range(len(names)):
                for y in range(x + 1, len(names)):
                    i, j = names[x], names[y]
                    Sw[(i, j)] = float(np.mean((src[i][sl, ci] - src[j][sl, ci]) ** 2))
            h = solve_hat(Sw, names)
            h3 = solve_hat({p: v for p, v in Sw.items() if 'lidar' not in p}, three) if len(three) >= 3 else {}
            for k in names:
                tv = np.mean(err[k][sl, ci] ** 2)
                rel[k].append(abs(h[k] - tv) / tv)
                if k in h3:
                    rel3[k].append(abs(h3[k] - tv) / tv)
        res['roll_rel'] = {k: float(np.median(v)) if v else None for k, v in rel.items()}
        res['roll_rel3'] = {k: float(np.median(v)) if v else None for k, v in rel3.items()}
        out[comp] = res
    return out


def main():
    data, outp = Path(sys.argv[1]), Path(sys.argv[2])
    allr = {}
    for name in sys.argv[3:]:
        D = np.load(data / f'{name}.npz')
        allr[name] = {}
        print(f'\n== {name}')
        for L in (1, 2, 5, 10):
            r = analyse(D, L)
            allr[name][L] = r
            for comp in COMP:
                c = r[comp]
                parts = []
                for k in c['true']:
                    parts.append(f"{k} {c['true'][k]:.1e}/{c['hat'][k]:.1e}"
                                 + (f"/3h {c['hat3'][k]:.1e}" if 'hat3' in c and k in c['hat3'] else '')
                                 + f" r{c['roll_rel'][k]:.2f}"
                                 + (f"/{c['roll_rel3'][k]:.2f}" if c['roll_rel3'].get(k) is not None else ''))
                xc = c.get('hat_cross', {})
                xs = f" | rho w-a true {c['rho_wheels_amcl']:+.2f} est {xc.get('X:wheels-amcl', np.nan) / np.sqrt(abs(c['true']['wheels'] * c['true']['amcl'])):+.2f}" if xc else ''
                print(f"  L={L:2d} n={r['n']:4d} {comp:4s}: " + ' | '.join(parts) + xs)
    json.dump(allr, open(outp, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
