#!/usr/bin/env python3
"""Offline kidnapping test of the arbiter: the map localizer and the filter jump by (8, -5 m,
0.3 rad) at a given time (arbiter_replay kidnap_at); detection delay (re-initialization from a
biased source) and error after it, against the ground truth.

usage: arb_kidnap.py <tag> [replay key=value ...]   writes $H/tch/replay/<tag>/kidnap.json
"""
import os
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

T = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws')) / 'tch'
BIN = os.environ.get('INOUT_WS', '/home/migueldm/C_Easynav') + '/install/easynav_source_arbiter/lib/easynav_source_arbiter/arbiter_replay'
CASES = [('b01_full', 330), ('campus_f9p', 150), ('campus_gq7', 150), ('pk_full', 280),
         ('pk_full', 520), ('p00_full', 120), ('corridor_f9p', 20)]


def main():
    tag, extra = sys.argv[1], sys.argv[2:]
    out = T / 'replay' / tag
    out.mkdir(parents=True, exist_ok=True)
    procs = []
    for name, at in CASES:
        h = 'imu' if name.startswith('p00') else 'odom'
        procs.append(subprocess.Popen([BIN, str(T / f'data/{name}_events.csv'), str(out / f'{name}_{at}'),
                                       f'heading={h}', f'kidnap_at={at}', 'kidnap_dx=8', 'kidnap_dy=-5',
                                       'kidnap_dyaw=0.3'] + extra))
    for p in procs:
        p.wait()
    res = {}
    for name, at in CASES:
        D = np.load(T / f'data/{name}.npz')
        gt = D['gt']
        p = np.genfromtxt(out / f'{name}_{at}_pose.csv', delimiter=',', names=True)
        e = np.genfromtxt(out / f'{name}_{at}_epochs.csv', delimiter=',', names=True)
        err = np.hypot(p['x'] - np.interp(p['t'], gt[:, 0], gt[:, 1]), p['y'] - np.interp(p['t'], gt[:, 0], gt[:, 2]))
        tk = e['t'][np.argmax(e['kidnapped'] > 0)]
        re_ = e['t'][(e['kidnap_reinit'] >= 0) & (e['t'] >= tk)]
        det = float(re_[0] - tk) if len(re_) else float('nan')

        def rms(a, b):
            m = (p['t'] >= tk + a) & (p['t'] < tk + b) & (p['t'] <= gt[-1, 0])
            return float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float('nan')
        res[f'{name}_{at}'] = dict(detect=det, e30_60=rms(30, 60), e60_120=rms(60, 120), rest=rms(120, 1e9))
        r = res[f'{name}_{at}']
        print(f"{name}_{at}: detected after {det:.1f} s, RMS 30-60 s {r['e30_60']:.2f}, 60-120 s {r['e60_120']:.2f}, rest {r['rest']:.2f}")
    json.dump(res, open(out / 'kidnap.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
