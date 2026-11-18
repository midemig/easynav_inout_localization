#!/usr/bin/env python3
"""Emulated UWB positions for the arbiter's replays: under cover (the 'covered' flag), 5 Hz,
position = ground truth + permanent offset (the anchors' survey against the map) + NLOS multipath
(Gauss-Markov bursts) + white noise; the reported deviation rises during NLOS (as a solver's
residual does), but not as much as the error. Writes <name>_uwb.npz (adds 'uwb': t, x, y, sx, sy,
and 'uwb_truth': t, permanent x, y, multipath x, y) and <name>_uwb_events.csv (U lines added).

usage: arb_uwb.py <data dir> <name> [...]
"""
import sys
from pathlib import Path

import numpy as np

RATE = 5.0
OFFSET = np.array([0.30, -0.20])     # permanent (m)
WHITE = 0.08                         # m
NLOS_RATE = 1 / 60.0                 # episodes per second under cover
NLOS_DUR = (5.0, 15.0)               # s
NLOS_SIGMA, NLOS_TAU = 0.5, 3.0      # m, s
LOS_SIGMA = 0.05


def emulate(D, seed=7):
    rng = np.random.default_rng(seed)
    gt, cov = D['gt'], D['covered']
    t = np.arange(gt[0, 0], gt[-1, 0], 1.0 / RATE)
    covered = np.interp(t, cov[:, 0], cov[:, 1]) > 0.5
    nlos = np.zeros(len(t), bool)
    i = 0
    while i < len(t):
        if covered[i] and rng.random() < NLOS_RATE / RATE:
            n = int(rng.uniform(*NLOS_DUR) * RATE)
            nlos[i:i + n] = True
            i += n
        i += 1
    mp = np.zeros((len(t), 2))
    phi = np.exp(-1.0 / (RATE * NLOS_TAU))
    for k in range(1, len(t)):
        s = NLOS_SIGMA if nlos[k] else LOS_SIGMA
        mp[k] = phi * mp[k - 1] + s * np.sqrt(1 - phi * phi) * rng.standard_normal(2)
    pos = np.stack([np.interp(t, gt[:, 0], gt[:, 1]), np.interp(t, gt[:, 0], gt[:, 2])], 1)
    meas = pos + OFFSET + mp + WHITE * rng.standard_normal((len(t), 2))
    sig = np.where(nlos, 0.25, 0.1)
    m = covered
    uwb = np.column_stack([t[m], meas[m], sig[m], sig[m]])
    truth = np.column_stack([t[m], np.tile(OFFSET, (m.sum(), 1)), mp[m]])
    return uwb, truth


def main():
    data = Path(sys.argv[1])
    for name in sys.argv[2:]:
        D = dict(np.load(data / f'{name}.npz'))
        uwb, truth = emulate(D)
        D['uwb'], D['uwb_truth'] = uwb, truth
        np.savez(data / f'{name}_uwb.npz', **D)
        ev = [l for l in open(data / f'{name}_events.csv') if not l.startswith('U,')]
        head, body = ev[0], ev[1:]
        lines = [(float(l.split(',')[1]), l) for l in body]
        lines += [(r[0], f'U,{r[0]:.6f},{r[1]:.6g},{r[2]:.6g},{r[3]:.4g},{r[4]:.4g}\n') for r in uwb]
        lines.sort(key=lambda x: x[0])
        with open(data / f'{name}_uwb_events.csv', 'w') as f:
            f.write(head)
            f.writelines(l for _, l in lines)
        print(f'{name}: {len(uwb)} UWB fixes ({len(uwb) / RATE:.0f} s under cover)')


if __name__ == '__main__':
    main()
