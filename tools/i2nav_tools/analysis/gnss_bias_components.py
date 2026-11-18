#!/usr/bin/env python3
"""Can the GNSS bias be split into components that a map-based localizer (AMCL) and the wheel
odometry estimate where they work, and that are then subtracted where AMCL does not work (open
spaces, long corridors)? And does GNSS ever reduce AMCL's error?

Components of the bias b(t) = fix - true antenna position:
- c: common to the whole session (atmosphere, orbits, clocks, georeference): estimated with a long
  exponential average (300 s) of the measured bias z = fix - AMCL;
- m: slow, place-dependent (multipath, NLOS: depends on the surroundings and on the satellites'
  geometry): z - c; tested for repeatability when revisiting a place;
- w: white noise.

AMCL-less blocks: AMCL is removed for L s (60, 180) starting every 30 s, outside cover; the bias in
the block is predicted only with what was learnt before it:
  crudo         no correction
  constante     c
  congelado     the last total bias (10 s average) kept
  decae         c + (b_last - c) exp(-dt / 30 s)
  mapa          c + mean of the place-dependent part learnt within 3 m of the position (fix - c),
                else decae
  odometria     b_last + (fix displacement - odometry displacement) since the block's start (the
                position is then AMCL's last one plus the odometry: dead reckoning)
  constante σ ok, decae σ ok: c and b_last learnt only while the receiver reports a deviation under
                1.5 times its median in the open (not while it converges after an exit)
  combinado     odometria weighted exp(-dt / 30 s), then decae
The AMCL is the real run where it exists (runs/<run>/rec), else the ground truth + 0.15 m noise.

usage: gnss_bias_components.py <gnss_transitions dir> <out dir> [<key>:<run> ...]
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

GTD, OUT = sys.argv[1], Path(sys.argv[2])
REAL = dict(a.split(':') for a in sys.argv[3:])
sys.argv = [sys.argv[0], GTD, str(OUT)]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnss_bias as GB  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
BLOCKS = (60.0, 180.0)
PRED = ('crudo', 'constante', 'congelado', 'decae', 'mapa', 'odometria', 'constante σ ok', 'decae σ ok', 'combinado')


def ema_series(t, z, avail, tau):
    est = np.full((len(t), 2), np.nan)
    b, tl = None, None
    for i in range(len(t)):
        if avail[i]:
            b = z[i].copy() if b is None else b + (1 - math.exp(-(t[i] - tl) / tau)) * (z[i] - b)
            tl = t[i]
        if b is not None:
            est[i] = b
    return est


def analyse(key):
    R, A, S, E = GB.load(key)
    t, e, v, ctx, fix = A['t'], A['err'], A['valid'], A['ctx'], A['fix_xy']
    truth = np.where(np.isfinite(fix - e), fix - e, E['ant'])
    real = key in REAL
    if real:
        axy, aok = GB.amcl_track(E['ds'], E['seq'], S, E, R['lag'], REAL[key])
    else:
        axy = truth + rng.normal(0, 0.15, truth.shape)
        aok = np.ones(len(t), bool)
    z = fix - axy                                       # measured bias
    avail = v & aok & np.isfinite(z[:, 0]) & (ctx != 'covered')
    out = dict(name=R['name'], ds=E['ds'], amcl='real' if real else 'simulado')

    # --- does GNSS help AMCL? (real runs): GNSS minus the bias learnt 10 s earlier vs AMCL
    if real:
        b10 = ema_series(t, z, avail, 10.0)
        k = np.searchsorted(t, t - 10.0, side='right') - 1
        bd = np.where((k >= 0)[:, None], b10[np.clip(k, 0, None)], np.nan)
        gc = np.hypot(*(e - bd).T)
        ae = np.hypot(*(axy - truth).T)
        m = v & aok & np.isfinite(gc) & (ctx != 'covered')
        bad = m & (ae > 1.0)
        # a fixed-weight fusion: AMCL sigma 0.15 m, compensated GNSS sigma 1 m
        wA, wG = 1 / 0.15 ** 2, 1 / 1.0 ** 2
        fused = (wA * axy + wG * (fix - bd)) / (wA + wG)
        fe = np.hypot(*(fused - truth).T)
        out['help'] = dict(n=int(m.sum()), gnss_better=float(np.mean(gc[m] < ae[m])),
                           amcl_rms=float(np.sqrt(np.mean(ae[m] ** 2))),
                           fused_rms=float(np.sqrt(np.mean(fe[m] ** 2))),
                           n_bad=int(bad.sum()),
                           amcl_bad_rms=float(np.sqrt(np.mean(ae[bad] ** 2))) if bad.any() else float('nan'),
                           gnss_bad_rms=float(np.sqrt(np.mean(gc[bad] ** 2))) if bad.any() else float('nan'),
                           fused_bad_rms=float(np.sqrt(np.mean(fe[bad] ** 2))) if bad.any() else float('nan'))

    # --- decomposition with the true error (diagnostic)
    vo = v & (ctx != 'covered')
    c_true = e[vo].mean(0)
    # revisits: same place (< 3 m), later than 60 s, outdoors; does the place-dependent part repeat?
    idx = np.nonzero(vo)[0]
    tree = cKDTree(truth[idx])
    rev = {b: [] for b in ('1-3 min', '3-10 min', '>10 min')}
    for a_, i in enumerate(idx):
        for j_ in tree.query_ball_point(truth[i], 3.0):
            j = idx[j_]
            dt = t[i] - t[j]
            if dt < 60:
                continue
            bn = '1-3 min' if dt < 180 else '3-10 min' if dt < 600 else '>10 min'
            rev[bn].append((e[i] - c_true, e[j] - c_true))
    out['revisit'] = {}
    for bn, pr in rev.items():
        if len(pr) < 20:
            continue
        P = np.array(pr)
        now, before = P[:, 0], P[:, 1]
        out['revisit'][bn] = dict(
            n=len(P), rms_now=float(np.sqrt(np.mean(np.sum(now ** 2, 1)))),
            rms_pred=float(np.sqrt(np.mean(np.sum((now - before) ** 2, 1)))),
            corr=float(np.sum(now * before) / math.sqrt(np.sum(now ** 2) * np.sum(before ** 2))))

    # --- AMCL-less blocks
    c_est = ema_series(t, z, avail, 300.0)
    b_last = ema_series(t, z, avail, 10.0)
    # learning only while the receiver reports its usual deviation (not converging after an exit)
    sh = np.sqrt((A['sig'] ** 2).mean(1))
    s_ok = sh < 1.5 * np.nanmedian(sh[v & (ctx == 'open')] if (v & (ctx == 'open')).sum() > 30 else sh[v])
    c_ok = ema_series(t, z, avail & s_ok, 300.0)
    b_ok = ema_series(t, z, avail & s_ok, 10.0)
    od = S['odom'] if (S['odom'] is not None and len(S['odom'])) else None
    if od is not None:
        ta = E['t_abs']
        ox, oy = np.interp(ta, od[:, 0], od[:, 1]), np.interp(ta, od[:, 0], od[:, 2])
        oyaw = np.interp(ta, od[:, 0], np.unwrap(od[:, 3]))
        lv = S['lever'][:2]
    res = {L: {p: [] for p in PRED} for L in BLOCKS}
    res_t = {L: {p: {} for p in PRED} for L in BLOCKS}
    for L in BLOCKS:
        for t0 in np.arange(t[0] + 120, t[-1] - L, 30.0):
            i0 = np.searchsorted(t, t0) - 1
            if i0 < 0 or not np.isfinite(c_est[i0, 0]) or not np.isfinite(b_last[i0, 0]):
                continue
            blk = np.nonzero(v & (ctx != 'covered') & (t >= t0) & (t < t0 + L))[0]
            if len(blk) < 0.5 * L * 0.9:
                continue
            c0, bl = c_est[i0], b_last[i0]
            # place-dependent part learnt before t0: (position, z - c at that time)
            learn = np.nonzero(avail & (t < t0))[0]
            mres = z[learn] - c_est[learn]
            mpos = axy[learn]
            mt = cKDTree(mpos) if len(learn) else None
            dt = t[blk] - t0
            preds = {
                'crudo': np.zeros((len(blk), 2)),
                'constante': np.tile(c0, (len(blk), 1)),
                'congelado': np.tile(bl, (len(blk), 1)),
                'decae': c0 + (bl - c0) * np.exp(-dt / 30.0)[:, None],
            }
            mp = preds['decae'].copy()
            if mt is not None:
                q = fix[blk] - c0                      # where the robot is, without AMCL
                for n, i in enumerate(blk):
                    nb = mt.query_ball_point(q[n], 3.0)
                    if len(nb) >= 3:
                        mp[n] = c0 + np.median(mres[nb], 0)
            preds['mapa'] = mp
            if np.isfinite(c_ok[i0, 0]) and np.isfinite(b_ok[i0, 0]):
                preds['constante σ ok'] = np.tile(c_ok[i0], (len(blk), 1))
                preds['decae σ ok'] = c_ok[i0] + (b_ok[i0] - c_ok[i0]) * np.exp(-dt / 30.0)[:, None]
            if od is not None and v[i0]:
                # bias change since t0 from the fixes and the odometry (heading at t0 from AMCL;
                # here the true heading, AMCL's is within a fraction of a degree)
                th = E['yaw'][i0] - oyaw[i0]
                dx, dy = ox[blk] - ox[i0], oy[blk] - oy[i0]
                dodo = np.c_[np.cos(th) * dx - np.sin(th) * dy, np.sin(th) * dx + np.cos(th) * dy]

                def lev(yw):
                    return np.c_[np.cos(yw) * lv[0] - np.sin(yw) * lv[1], np.sin(yw) * lv[0] + np.cos(yw) * lv[1]]
                dodo += lev(E['yaw'][blk]) - lev(np.full(len(blk), E['yaw'][i0]))
                preds['odometria'] = bl + (fix[blk] - fix[i0]) - dodo
                # odometry first, then the decaying bias (the odometry's drift grows)
                w = np.exp(-dt / 30.0)[:, None]
                preds['combinado'] = w * preds['odometria'] + (1 - w) * preds['decae']
            for p, b in preds.items():
                r = e[blk] - b
                res[L][p].append(np.sum(r ** 2, 1))
                for lo, hi in ((0, 30), (30, 60), (60, 120), (120, 180)):
                    m = (dt >= lo) & (dt < hi)
                    if m.any():
                        res_t[L][p].setdefault(f'{lo}-{hi}', []).append(np.sum(r[m] ** 2, 1))
    out['blocks'] = {}
    for L in BLOCKS:
        out['blocks'][str(int(L))] = {
            p: dict(mse=float(np.mean(np.concatenate(x))) if x else float('nan'),
                    n=int(sum(len(a) for a in x)),
                    by_t={k_: float(np.mean(np.concatenate(v_))) for k_, v_ in res_t[L][p].items()})
            for p, x in res[L].items()}
    out['c_true'] = c_true.tolist()
    out['c_est_end'] = c_est[-1].tolist() if np.isfinite(c_est[-1, 0]) else None
    out['rms_out'] = float(np.sqrt(np.mean(np.sum(e[vo] ** 2, 1))))
    b = out['blocks']['180']
    print(f"{R['name']} ({out['amcl']} AMCL): outdoor RMS {out['rms_out']:.2f} | 180 s without AMCL: "
          + ', '.join(f"{p} {math.sqrt(b[p]['mse']):.2f}" for p in PRED if np.isfinite(b[p]['mse']))
          + (f" | GNSS better than AMCL {100 * out['help']['gnss_better']:.0f} %, AMCL>1 m: {out['help']['n_bad']} epochs"
             if 'help' in out else ''), flush=True)
    return out


keys = sorted(p.stem for p in Path(GTD).glob('*.yaml'))
allres = {k: analyse(k) for k in keys}
json.dump(allres, open(OUT / 'components.json', 'w'), indent=1, default=float)
