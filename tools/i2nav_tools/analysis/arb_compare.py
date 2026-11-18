#!/usr/bin/env python3
"""Compares offline replays (eval.json of tch_eval.py) by RMS per combination.

usage: arb_compare.py <tag> [<tag> ...]   (tags under $H/tch/replay)
"""
import os
import json
import sys

T = os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws') + '/tch/replay/'
tags = sys.argv[1:]
E = {t: json.load(open(T + t + '/eval.json')) for t in tags}
names = [k for k in E[tags[0]] if all(k in E[t] for t in tags)]
print(f"{'':15s}" + ''.join(f'{t:>9s}' for t in tags))
for k in names:
    print(f'{k:15s}' + ''.join(f"{E[t][k]['tch']['all']['rms']:9.2f}" for t in tags))
print(f"{'mean':15s}" + ''.join(f"{sum(E[t][k]['tch']['all']['rms'] for k in names) / len(names):9.2f}" for t in tags))
