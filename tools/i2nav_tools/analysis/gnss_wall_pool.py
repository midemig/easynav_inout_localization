#!/usr/bin/env python3
"""Pools gnss_wall.py's results over sequences and tests whether, next to a wall, the error of
the GNSS is larger across the wall than along it.

Units of test: the stretches along one wall (15+ consecutive fixes, robot moving), against
non-overlapping 20-fix windows in the open (robot moving; the robot's lateral axis plays the
wall normal's part, as the robot drives along the walls).

usage: gnss_wall_pool.py <dir> <seq> [<seq> ...] [--receiver f9p]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path)
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--receiver', default='f9p')
    args = ap.parse_args()

    st, win, agg = [], [], []
    for s in args.seqs:
        r = yaml.safe_load(open(args.dir / f'{s}_{args.receiver}.yaml'))
        for x in r['stretches']:
            x['seq'] = s
            st.append(x)
        for x in r.get('open_windows', []):
            x['seq'] = s
            win.append(x)
        for row in r['summary']:
            if row['label'].startswith('near wall: perpendicular'):
                agg.append((s, row))
    print(f'{len(st)} stretches along one wall, {len(win)} open windows, '
          f'over {len(args.seqs)} sequences')
    if not st or not win:
        return

    # 1. All near-wall fixes, per sequence
    print('\nAll near-wall fixes (rms perpendicular | along, reported sigma):')
    for s, row in agg:
        print(f"  {s:12s} n={row['n']:4d} {row['rms_a']:5.2f} | {row['rms_b']:5.2f} m, sigma "
              f"{row['sigma']:.2f}")

    print('\nStretches:')
    for x in st:
        print(f"  {x['seq']:12s} {x['t0']:6.0f}-{x['t1']:6.0f} s wall {x['dist']:4.1f} m "
              f"{x['height']:4.0f} m high | perp mean {x['mean_perp']:+5.2f} std {x['std_perp']:4.2f} "
              f"rms {x['rms_perp']:4.2f} | along mean {x['mean_par']:+5.2f} std {x['std_par']:4.2f} "
              f"rms {x['rms_par']:4.2f} | sigma {x['sigma']:4.2f} | perp before {x['perp_before']:+5.2f}")

    mp = np.array([x['mean_perp'] for x in st])
    ma = np.array([x['mean_par'] for x in st])
    rp = np.array([x['rms_perp'] for x in st])
    ra = np.array([x['rms_par'] for x in st])
    sp = np.array([x['std_perp'] for x in st])
    sa = np.array([x['std_par'] for x in st])
    sg = np.array([x['sigma'] for x in st])
    wl, wo = np.array([w['mean_lat'] for w in win]), np.array([w['mean_lon'] for w in win])
    wrl, wro = np.array([w['rms_lat'] for w in win]), np.array([w['rms_lon'] for w in win])
    wsl, wso = np.array([w['std_lat'] for w in win]), np.array([w['std_lon'] for w in win])

    def binom(k, n):
        return stats.binomtest(k, n, 0.5, alternative='greater').pvalue

    print('\nTests (one-sided):')
    k = int((np.abs(mp) > np.abs(ma)).sum())
    kc = int((np.abs(wl) > np.abs(wo)).sum())
    print(f'  bias mostly across the wall: {k}/{len(st)} stretches (binomial vs 50 %: p = '
          f'{binom(k, len(st)):.3f}); in the open, mostly across the heading: {kc}/{len(win)}')
    k = int((mp < 0).sum())
    print(f'  bias towards the wall: {k}/{len(st)} (p = {binom(k, len(st)):.3f})')
    lr, lc = np.log(rp / ra), np.log(wrl / wro)
    u = stats.mannwhitneyu(lr, lc, alternative='greater')
    print(f'  rms across/along: stretches median {math.exp(np.median(lr)):.2f}x, open windows '
          f'{math.exp(np.median(lc)):.2f}x (Mann-Whitney p = {u.pvalue:.3f})')
    ls, lsc = np.log(sp / sa), np.log(wsl / wso)
    u2 = stats.mannwhitneyu(ls, lsc, alternative='two-sided')
    print(f'  std (without the bias) across/along: stretches median {math.exp(np.median(ls)):.2f}x,'
          f' open {math.exp(np.median(lsc)):.2f}x (two-sided p = {u2.pvalue:.3f})')
    pb = np.array([x['perp_before'] for x in st])
    lb = np.array([w['lat_before'] for w in win])
    ok, okc = np.isfinite(pb), np.isfinite(lb)
    if ok.sum() >= 3 and okc.sum() >= 3:
        d, dc = np.abs(mp[ok] - pb[ok]), np.abs(wl[okc] - lb[okc])
        u3 = stats.mannwhitneyu(d, dc, alternative='greater')
        print(f'  change of the across bias from the 60 s before: stretches median {np.median(d):.2f}'
              f' m, open windows {np.median(dc):.2f} m (Mann-Whitney p = {u3.pvalue:.3f})')

    # The bias the wall adds: the stretch's mean error minus the error of the 60 s before (what
    # the whole session shares, e.g. the atmosphere, cancels out), split across | along
    dpp = np.array([x['mean_perp_n'] - x['perp_before'] for x in st])
    dpa = np.array([x['mean_par_n'] - x['par_before'] for x in st])
    ok = np.isfinite(dpp) & np.isfinite(dpa)
    cl = np.array([w['mean_lat'] - w['lat_before'] for w in win])
    co = np.array([w['mean_lon'] - w['lon_before'] for w in win])
    okc = np.isfinite(cl) & np.isfinite(co)
    if ok.sum() >= 3:
        k = int((np.abs(dpp[ok]) > np.abs(dpa[ok])).sum())
        kc = int((np.abs(cl[okc]) > np.abs(co[okc])).sum())
        print(f'  change from the 60 s before, mostly across the wall: {k}/{ok.sum()} (p = '
              f'{binom(k, int(ok.sum())):.3f}); open windows mostly across the heading: '
              f'{kc}/{okc.sum()}')
        k = int((dpp[ok] < 0).sum())
        print(f'  change towards the wall: {k}/{ok.sum()} (p = {binom(k, int(ok.sum())):.3f})')
        r = np.log(np.abs(dpp[ok]) / np.maximum(np.abs(dpa[ok]), 1e-3))
        rc = np.log(np.abs(cl[okc]) / np.maximum(np.abs(co[okc]), 1e-3))
        u4 = stats.mannwhitneyu(r, rc, alternative='greater')
        print(f'  |change across| / |change along|: stretches median {math.exp(np.median(r)):.2f}x, '
              f'open {math.exp(np.median(rc)):.2f}x (Mann-Whitney p = {u4.pvalue:.3f})')
        m = np.hypot(dpp[ok], dpa[ok])
        mc = np.hypot(cl[okc], co[okc])
        u5 = stats.mannwhitneyu(m, mc, alternative='greater')
        print(f'  size of the change: stretches median {np.median(m):.2f} m, open {np.median(mc):.2f}'
              f' m (Mann-Whitney p = {u5.pvalue:.3f})')

    print('\nReported sigma against the real error (rms per axis / reported sigma):')
    print(f'  stretches: across {np.median(rp / sg):.2f}, along {np.median(ra / sg):.2f} '
          f'(median over stretches)')
    print(f"  open windows: across {np.median(wrl / np.array([w['sigma'] for w in win])):.2f}, "
          f"along {np.median(wro / np.array([w['sigma'] for w in win])):.2f}")


if __name__ == '__main__':
    main()
