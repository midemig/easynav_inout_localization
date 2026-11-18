"""Loading of `<name>_scans.npz` (recreated 2026-11-10; the original module was lost).

load_scans(name) returns a dict with the arrays in memory (stamps int64 ns, offsets int64 (N+1,),
pts float32 (M,4): x, y, z in the laser frame and time offset w.r.t. the header stamp).
Loading into memory matters: slicing an NpzFile member re-reads the whole array each time.
"""
import numpy as np


def load_scans(name):
    path = name if name.endswith('.npz') else name + '_scans.npz'
    with np.load(path) as d:
        return {'stamps': d['stamps'], 'offsets': d['offsets'], 'pts': d['pts']}
