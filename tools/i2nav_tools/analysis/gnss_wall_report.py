#!/usr/bin/env python3
"""Tables and figures of gnss_wall.py's results.

usage: gnss_wall_report.py <dir with <seq>_<receiver>.npz/.yaml>
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

D = Path(sys.argv[1])
SEQS = ('building00', 'building01', 'parking00')


def robust(d, sel):
    e = np.hypot(*d['err'][sel].T)
    return len(e), np.median(e), np.mean(e > 1.0), np.median(d['sigma'][sel])


print('Robust statistics (horizontal error |e|): n, median, fraction > 1 m, median reported sigma')
for r in ('f9p', 'oem7'):
    for s in SEQS:
        d = np.load(D / f'{s}_{r}.npz')
        out = []
        for name, sel in (('near wall', d['near']), ('open', d['open']),
                          ('under cover', d['covered'])):
            n, med, f1, sig = robust(d, sel)
            out.append(f'{name} n={n:4d} med {med:5.2f} >1m {100 * f1:3.0f}% sigma {sig:5.2f}')
        print(f'  {r.upper():4s} {s:10s} | ' + ' | '.join(out))

print('\nF9P error against sky visibility (fraction of azimuths clear above 15 deg, from the map)')
bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, s in zip(axes, SEQS):
    d = np.load(D / f'{s}_f9p.npz')
    sky = d['sky_open']
    e = np.hypot(*d['err'].T)
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (sky >= a) & (sky < b)
        if sel.sum() < 10:
            continue
        rows.append(((a + b) / 2, np.sqrt((e[sel] ** 2).mean() / 2), np.sqrt((d['sigma'][sel] ** 2).mean()),
                     sel.sum()))
    rows = np.array(rows)
    print(f'  {s}: ' + ', '.join(f'sky {x:.1f}: real per-axis rms {r:.2f} m vs sigma {g:.2f} (n={int(n)})'
                                  for x, r, g, n in rows))
    ax.plot(rows[:, 0], rows[:, 1], 'o-', label='real error (rms per axis)')
    ax.plot(rows[:, 0], rows[:, 2], 's--', label='reported sigma')
    ax.set_title(f'{s} (F9P)')
    ax.set_xlabel('sky open above 15 deg (fraction of azimuths)')
    ax.grid(alpha=0.3)
axes[0].set_ylabel('m')
axes[0].legend()
fig.tight_layout()
fig.savefig(D / 'f9p_error_vs_sky.png', dpi=130)

# Stretches along one wall
for s in SEQS:
    res = yaml.safe_load(open(D / f'{s}_f9p.yaml'))
    st = res['stretches']
    if not st:
        continue
    d = np.load(D / f'{s}_f9p.npz')
    fig = plt.figure(figsize=(4.2 * len(st), 11))
    for k, r in enumerate(st):
        sel = (d['t'] >= r['t0'] - 0.1) & (d['t'] <= r['t1'] + 0.1) & d['near']
        ant, err = d['ant'][sel], d['err'][sel]
        n = np.nanmean(d['normal'][sel], axis=0)
        n /= np.linalg.norm(n)
        tng = np.array([-n[1], n[0]])
        # top view
        ax = fig.add_subplot(3, len(st), k + 1)
        c = ant[:, :2].mean(0)
        w = d['wall_xy']
        m = np.hypot(*(w - c).T) < 30
        ax.plot(w[m, 0] - c[0], w[m, 1] - c[1], 's', ms=2, color='0.4', label='wall columns')
        ax.plot(ant[:, 0] - c[0], ant[:, 1] - c[1], 'g.-', label='antenna (truth)')
        ax.quiver(ant[:, 0] - c[0], ant[:, 1] - c[1], err[:, 0], err[:, 1], angles='xy',
                  scale_units='xy', scale=1, color='r', width=0.004, label='F9P error')
        ax.arrow(0, 0, 3 * n[0], 3 * n[1], color='b', width=0.15)
        ax.set_aspect('equal')
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)
        ax.set_title(f"{s} {r['t0']:.0f}-{r['t1']:.0f} s\nwall {r['dist']:.1f} m, "
                     f"{r['height']:.0f} m high (blue: normal)", fontsize=9)
        if k == 0:
            ax.legend(fontsize=7, loc='lower left')
        # error in the wall's frame
        ax = fig.add_subplot(3, len(st), len(st) + k + 1)
        ep, ea = err @ n, err @ tng
        ax.plot(ea, ep, 'r.')
        th = np.linspace(0, 2 * np.pi, 100)
        sig = r['sigma']
        ax.plot(sig * np.cos(th), sig * np.sin(th), 'k--', label=f'reported 1 sigma ({sig:.2f} m)')
        mu = np.array([ea.mean(), ep.mean()])
        wv, vv = np.linalg.eigh(np.cov(np.stack([ea, ep])))
        el = vv @ np.diag(np.sqrt(np.maximum(wv, 0))) @ np.stack([np.cos(th), np.sin(th)])
        ax.plot(mu[0] + el[0], mu[1] + el[1], 'r-', label='real: mean (+) and 1 sigma')
        ax.plot(*mu, 'r+', ms=12, mew=2)
        ax.axhline(0, color='0.7')
        ax.axvline(0, color='0.7')
        ax.set_aspect('equal')
        lim = max(3.0, 1.2 * np.abs(np.r_[ep, ea]).max())
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel('along the wall (m)')
        ax.set_ylabel('perpendicular, + away from the wall (m)')
        ax.set_title(f"rms perp {r['rms_perp']:.2f} / along {r['rms_par']:.2f} m", fontsize=9)
        ax.legend(fontsize=7)
        # sky mask
        ax = fig.add_subplot(3, len(st), 2 * len(st) + k + 1, projection='polar')
        mask = d['masks'][sel].mean(0)
        az = np.radians(np.arange(0, 360, 5) + 2.5)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.fill_between(np.r_[az, az[0]], 90, 90 - np.r_[mask, mask[0]], color='0.5', alpha=0.6)
        ax.set_rlim(0, 90)
        ax.set_yticks([30, 60, 90])
        ax.set_yticklabels(['60', '30', '0 deg'], fontsize=7)
        ax.plot(np.arctan2(-n[0], -n[1]), 85, 'b^')
        ax.set_title(f"sky mask (grey: blocked), open {r['sky_open']:.2f}\n^: towards the wall",
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(D / f'{s}_f9p_wall_stretches.png', dpi=120)
    print(f'figure {D / f"{s}_f9p_wall_stretches.png"}')
print(f'figure {D / "f9p_error_vs_sky.png"}')
