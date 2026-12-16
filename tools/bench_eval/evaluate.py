"""Run configurations over the bench and tabulate errors.   python evaluate.py <tag>=<method>[,k=v...] ... [--map full|indoor] [--bias deg/min]"""
import argparse
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

from benchlib import DATA, GridMap, Seq, sequences
from methods import run

OUT = os.path.join(DATA, 'runs')
_maps = {}


def get_map(name, seq=''):
    fn = os.path.join(DATA, f'map_{name}_{seq}.npz')          # per-sequence maps (real: cross-sequence)
    if not os.path.exists(fn):
        fn = os.path.join(DATA, f'map_{name}.npz')
    if fn not in _maps:
        _maps[fn] = GridMap.load(fn)
    return _maps[fn]


def job(a):
    tag, method, opts, mapname, bias, name = a
    seq = Seq(name)
    r = run(seq, get_map(mapname, name), method, gyro_bias=np.radians(bias) / 60.0, **opts)
    g = seq.gt_at(r[:, 0])
    err = np.hypot(r[:, 1] - g[:, 0], r[:, 2] - g[:, 1])
    lab = seq.label_at(r[:, 0])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f'{tag}_{mapname}_b{bias:g}_{name}.npz'), r=r, err=err, lab=lab, gt=g)
    return tag, name, r, err, lab


def stats(err, lab, t):
    ch = np.flatnonzero(np.diff((lab == 0).astype(int)) != 0)
    trans = np.zeros(len(err), bool)
    for c in ch:
        trans |= np.abs(t - t[c]) < 20.0
    out = dict(mean=err.mean(), rmse=np.sqrt((err ** 2).mean()), p95=np.percentile(err, 95), max=err.max())
    for k, msk in (('in', (lab == 0) & ~trans), ('out', (lab != 0) & ~trans), ('tr', trans)):
        out[k] = err[msk].mean() if msk.any() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg', nargs='+')
    ap.add_argument('--map', default='indoor')
    ap.add_argument('--bias', type=float, default=0.0)
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--per-seq', action='store_true')
    a = ap.parse_args()
    names = a.seqs or sequences()
    jobs = []
    for c in a.cfg:
        tag, spec = c.split('=', 1)
        parts = spec.split(',')
        opts = {}
        for p in parts[1:]:
            k, v = p.split('=')
            opts[k] = (v == 'True') if v in ('True', 'False') else float(v)
        jobs += [(tag, parts[0], opts, a.map, a.bias, n) for n in names]
    with Pool(13) as pool:
        res = pool.map(job, jobs, chunksize=1)
    tags = list(dict.fromkeys(r[0] for r in res))
    print(f'map={a.map} gyro bias={a.bias} deg/min   (errors in m; mean over sequences of per-sequence stats)')
    print(f'{"config":22s} {"mean":>6s} {"rmse":>6s} {"p95":>6s} {"max":>6s} | {"in":>5s} {"out":>5s} {"trans":>5s} | worst seq (mean)  cons(err<2sig)')
    for tg in tags:
        S, cons = {}, []
        for _, name, r, err, lab in (x for x in res if x[0] == tg):
            S[name] = stats(err, lab, r[:, 0])
            cons.append(np.mean(err < 2 * np.maximum(r[:, 4], 1e-3)))
        ks = ('mean', 'rmse', 'p95', 'max', 'in', 'out', 'tr')
        avg = {k: np.nanmean([s[k] for s in S.values()]) for k in ks}
        avg['max'] = max(s['max'] for s in S.values())
        worst = max(S, key=lambda n: S[n]['mean'])
        print(f'{tg:22s} {avg["mean"]:6.2f} {avg["rmse"]:6.2f} {avg["p95"]:6.2f} {avg["max"]:6.2f} | {avg["in"]:5.2f} {avg["out"]:5.2f} {avg["tr"]:5.2f} | {worst} {S[worst]["mean"]:.2f}   {100*np.mean(cons):3.0f}%')
        if a.per_seq:
            for n in sorted(S):
                s = S[n]
                print(f'    {n} mean {s["mean"]:5.2f} max {s["max"]:6.2f} in {s["in"]:5.2f} out {s["out"]:5.2f} tr {s["tr"]:5.2f}')


if __name__ == '__main__':
    main()
