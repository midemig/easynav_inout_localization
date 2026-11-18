#!/usr/bin/env python3
"""Can the URJC receiver's error (bias) or its covariance be predicted? All the URJC sequences
with a reference trajectory: two_floors prueba_00..03 (only NavSatFix) and the GPS sequences of
2026-11-13 (gps_inout_1/2, bridge_1, canyon: also NAV-PVT, NAV-COV and NMEA GSV/GSA, i.e. the
satellites in view with their elevation, azimuth and C/N0 and the ones used in the fix).

Per fix: the error against the true antenna (map frame; reference <s>_ref_map.npz, antenna at the
lever arm, 0.27 m over base_link (tf_static)), the receiver's reported deviation, and
the surroundings from the 3D map (campus Bonxai map: two_floors + the 2026-11-13 sequences,
occupied 0.2 m voxels after free-space carving):
  - sky blocked: per 9 deg azimuth sector, the highest obstruction's elevation within 60 m; the
    fraction of the sky over 15 deg it hides;
  - roof: structure at > 70 deg of elevation in >= 6 of 8 sectors (as gnss_transitions);
  - time since the antenna left the last roof (s, capped at 120);
  - new sequences: satellites used, PDOP/HDOP, their mean C/N0, and each used satellite in line of
    sight or not (the ray from the antenna towards it through the map: NLOS), and the direction
    the NLOS satellites push the fix (a delayed pseudorange puts the receiver farther from the
    satellite: minus the sum of their horizontal unit vectors).

Questions:
  1. covariance: a model of log sigma (per axis) on those features, fitted by Gaussian likelihood
     of the 2D error, evaluated leaving one sequence out (NLL, coverage of the 95 % ellipse),
     against the reported sigma as is and scaled;
  2. bias direction: angle between the error and the NLOS push; by place: the 5 m cell's mean
     error in one sequence against another's on the same cells (same day: same satellites);
  3. persistence: how much of the error 10/30/60 s later the current one explains.

usage: gnss_predict.py <out dir> [seq ...]   (default: p00 p01 p02 p03 gi1 gi2 gb1 gc1)
"""

import os
import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Proj
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnss_transitions import PKG, read_xyz_pcd  # noqa: E402

A = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws')) / 'analysis'
ORIGIN = np.array([430170.0, 4459530.0])
LEVER = np.array([-0.240, 0.095])
ANT_Z = 0.273                # base_link -> gps_link (tf_static)
VOX = 0.2
NEW = ('gi1', 'gi2', 'gb1', 'gc1')
NAMES = dict(p00='two_floors prueba_00', p01='two_floors prueba_01', p02='two_floors prueba_02',
             p03='two_floors prueba_03', gi1='gps_inout_1', gi2='gps_inout_2',
             gb1='gps_inout_bridge_1', gc1='gps_inout_canyon')


class Grid:
    def __init__(self, pts):
        self.lo = pts.min(0) - 1.0
        idx = np.floor((pts - self.lo) / VOX).astype(int)
        self.shape = idx.max(0) + 2
        self.occ = np.zeros(self.shape, dtype=bool)
        self.occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        self.top = pts[:, 2].max()

    def blocked(self, org, d, max_range=80.0):
        """Rays from org (n,3) along unit d (n,3): hit an occupied voxel?"""
        hit = np.zeros(len(org), dtype=bool)
        for s in np.arange(1.0, max_range, VOX / 2):
            p = org + d * s
            live = (p[:, 2] <= self.top) & ~hit
            if not live.any():
                break
            k = np.floor((p[live] - self.lo) / VOX).astype(int)
            ok = ((k >= 0) & (k < self.shape)).all(1)
            h = np.zeros(live.sum(), dtype=bool)
            h[ok] = self.occ[k[ok, 0], k[ok, 1], k[ok, 2]]
            hit[np.nonzero(live)[0][h]] = True
        return hit


def load_map():
    """The campus Bonxai map (occupied voxels after free-space carving: no people or cars)."""
    return Grid(read_xyz_pcd(PKG / 'maps/urjc_campus_bonxai.pcd'))


def sky_profile(G, ant, n_sect=40, max_el=89.0):
    """Highest obstruction elevation (deg) per azimuth sector (from north, clockwise) at each
    antenna position: rays at 5 deg elevation steps."""
    els = np.arange(5.0, max_el, 5.0)
    prof = np.zeros((len(ant), n_sect))
    for si in range(n_sect):
        az = np.radians((si + 0.5) * 360.0 / n_sect)
        for el in els:
            e = np.radians(el)
            d = np.array([np.cos(e) * np.sin(az), np.cos(e) * np.cos(az), np.sin(e)])
            h = G.blocked(ant, np.tile(d, (len(ant), 1)), max_range=60.0)
            prof[h, si] = el
    return prof


def roof(G, ant):
    """Structure 7 m or less from the antenna at > 70 deg of elevation in >= 6 of 8 sectors (a
    roof, not a street canyon)."""
    hit = np.zeros((len(ant), 8), dtype=bool)
    for si in range(8):
        for daz in (-15.0, 0.0, 15.0):
            az = np.radians(si * 45.0 + 22.5 + daz)
            for el in (72.0, 78.0, 84.0):
                e = np.radians(el)
                d = np.array([np.cos(e) * np.sin(az), np.cos(e) * np.cos(az), np.sin(e)])
                hit[:, si] |= G.blocked(ant, np.tile(d, (len(ant), 1)), max_range=7.0)
    return hit.sum(1) >= 6


def session_bias(D):
    """The session's bias: median error in the open (no roof for 30 s, reported sigma < 3 m)."""
    m = D['valid'] & ~D['roof'] & (D['since_roof'] >= 30.0) & (D['sig'] < 3.0)
    if m.sum() < 20:
        m = D['valid'] & ~D['roof']
    return np.median(D['err'][m], 0), int(m.sum())


def load_seq(s, G):
    ref = np.load(A / f'{s}_ref_map.npz')
    P, ts = ref['poses'], ref['stamps'] * 1e-9
    keep = np.r_[True, np.diff(ts) > 0]
    P, ts = P[keep], ts[keep]
    valid = ref['valid'][keep] if 'valid' in ref.files else np.ones(len(ts), bool)
    g = np.load(A / f'{s}_basic.npz')['gps']
    tf = g[:, 0] * 1e-9
    m = (tf > ts[0]) & (tf < ts[-1])
    g, tf = g[m], tf[m]
    e_, n_ = Proj(proj='utm', zone=30, ellps='WGS84')(g[:, 4], g[:, 3])
    fix = np.stack([e_, n_], 1) - ORIGIN
    yaw = np.unwrap(Rotation.from_matrix(P[:, :3, :3]).as_euler('zyx')[:, 0])
    base = np.stack([np.interp(tf, ts, P[:, i, 3]) for i in range(3)], 1)
    yw = np.interp(tf, ts, yaw)
    ant = base + np.stack([np.cos(yw) * LEVER[0] - np.sin(yw) * LEVER[1],
                           np.sin(yw) * LEVER[0] + np.cos(yw) * LEVER[1], np.full_like(yw, ANT_Z)], 1)
    v = np.interp(tf, ts, valid.astype(float)) > 0.99
    spd = np.hypot(np.gradient(base[:, 0], tf), np.gradient(base[:, 1], tf))
    D = dict(seq=s, t=tf, err=fix - ant[:, :2], sig=np.sqrt(g[:, 6]), ant=ant, valid=v, speed=spd)
    prof = sky_profile(G, ant)
    D['prof'] = prof
    D['sky_blocked'] = np.clip((prof - 15.0) / 75.0, 0, 1).mean(1)
    D['roof'] = roof(G, ant)
    # time since the last roof
    since = np.full(len(tf), 120.0)
    last = -1e9
    for i in range(len(tf)):
        if D['roof'][i]:
            last = tf[i]
        since[i] = min(tf[i] - last, 120.0)
    D['since_roof'] = since
    D['bias_session'], D['n_open'] = session_bias(D)
    D['e_loc'] = D['err'] - D['bias_session']
    if s in NEW:
        add_receiver(D, s, G)
    return D


def add_receiver(D, s, G):
    R = np.load(A / f'{s}_gnss.npz')
    pvt, gsv, gsa = R['pvt'], R['gsv'], R['gsa']
    tf = D['t']
    j = np.clip(np.searchsorted(pvt[:, 0] * 1e-9, tf), 0, len(pvt) - 1)
    D['num_sv'] = pvt[j, 4]
    D['pdop'] = pvt[j, 10]
    D['hacc'] = pvt[j, 8]
    # the NMEA burst of an epoch: the GSV/GSA rows received within 0.5 s before the fix
    tg, ta = gsv[:, 0] * 1e-9, gsa[:, 0] * 1e-9
    n = len(tf)
    D['hdop'] = np.full(n, np.nan); D['cn0_used'] = np.full(n, np.nan)
    D['n_used'] = np.zeros(n); D['n_nlos'] = np.zeros(n); D['nlos_push'] = np.zeros((n, 2))
    D['cn0_nlos'] = []; D['cn0_los'] = []; D['el_sat'] = []
    for i in range(n):
        ma = (ta > tf[i] - 0.9) & (ta <= tf[i] + 0.1)
        mg = (tg > tf[i] - 0.9) & (tg <= tf[i] + 0.1)
        if not ma.any() or not mg.any():
            continue
        D['hdop'][i] = gsa[ma, 3][0]
        used = set()
        for row in gsa[ma]:
            for p in row[6:18]:
                if np.isfinite(p):
                    used.add((int(row[1]), int(p)))
        sats = gsv[mg]
        # one row per satellite (the last of the burst)
        u = {}
        for r in sats:
            u[(int(r[1]), int(r[2]))] = r
        rows = np.array([r for k, r in u.items() if k in used and np.isfinite(r[3]) and np.isfinite(r[4])
                         and r[5] > 0])
        if len(rows) == 0:
            continue
        el, az = np.radians(rows[:, 3]), np.radians(rows[:, 4])
        d = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], 1)
        bl = G.blocked(np.tile(D['ant'][i], (len(rows), 1)), d)
        D['n_used'][i] = len(rows)
        D['n_nlos'][i] = bl.sum()
        D['cn0_used'][i] = rows[:, 5].mean()
        D['nlos_push'][i] = -d[bl, :2].sum(0)
        D['cn0_nlos'] += list(rows[bl, 5]); D['cn0_los'] += list(rows[~bl, 5])
        D['el_sat'] += [(e_, b_, c_) for e_, b_, c_ in zip(rows[:, 3], bl, rows[:, 5])]
    D['nlos_frac'] = np.where(D['n_used'] > 0, D['n_nlos'] / np.maximum(D['n_used'], 1), np.nan)


# ------------------------------------------------------------------ covariance models
def nll(logsig, e2):
    """Per-epoch 2D Gaussian NLL (isotropic, sigma per axis), without constants."""
    return 2 * logsig + e2 / (2 * np.exp(2 * logsig))


def fit(X, e2, ridge=1e-3):
    w0 = np.zeros(X.shape[1])
    f = lambda w: np.mean(nll(X @ w, e2)) + ridge * np.sum(w[1:] ** 2)  # noqa: E731
    return minimize(f, w0, method='L-BFGS-B').x


def features(D, which):
    cols = {'1': np.ones(len(D['t'])), 'log_sig': np.log(D['sig']), 'sky': D['sky_blocked'],
            'roof': D['roof'].astype(float), 'since': np.exp(-D['since_roof'] / 30.0)}
    if 'num_sv' in D:
        cols.update(nlos=np.nan_to_num(D['nlos_frac']), cn0=(np.nan_to_num(D['cn0_used'], nan=30) - 30) / 10,
                    nsv=(D['num_sv'] - 15) / 5, hdop=np.log(np.nan_to_num(D['hdop'], nan=1.0)))
    return np.stack([cols[c] for c in which], 1)


MODELS = {
    'reported': None,
    'reported_scaled': ['1', 'log_sig'],
    'map': ['1', 'log_sig', 'sky', 'roof', 'since'],
    'receiver': ['1', 'log_sig', 'nlos', 'cn0', 'nsv', 'hdop'],
    'receiver_map': ['1', 'log_sig', 'sky', 'roof', 'since', 'nlos', 'cn0', 'nsv', 'hdop'],
}


def loso(DS, model, seqs, key='err', max_sig=np.inf):
    """Leave one sequence out: per held-out sequence NLL and 95 % coverage of the error `key`
    (err: total, e_loc: without the session bias), over the fixes reported under max_sig."""
    out = {}
    sel = lambda d: d['valid'] & (d['sig'] < max_sig)  # noqa: E731
    for s in seqs:
        te = DS[s]
        m_te = sel(te)
        e2 = np.sum(te[key][m_te] ** 2, 1)
        if MODELS[model] is None:
            ls = np.log(te['sig'][m_te])
        else:
            tr = [DS[o] for o in seqs if o != s]
            X = np.concatenate([features(d, MODELS[model])[sel(d)] for d in tr])
            y = np.concatenate([np.sum(d[key][sel(d)] ** 2, 1) for d in tr])
            w = fit(X, y)
            ls = features(te, MODELS[model])[m_te] @ w
        out[s] = dict(nll=float(np.mean(nll(ls, e2))), cover95=float(np.mean(e2 < 5.99 * np.exp(2 * ls))),
                      sigma_median=float(np.median(np.exp(ls))))
    return out


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    seqs = sys.argv[2:] or ['p00', 'p01', 'p02', 'p03', 'gi1', 'gi2', 'gb1', 'gc1']
    G = load_map()
    DS = {s: load_seq(s, G) for s in seqs}
    res = dict(sequences={}, covariance={}, direction={}, place={}, persistence={})
    print(f"{'seq':5s} {'n':>4s} {'roof%':>5s} {'err med':>7s} {'p95':>5s} {'sig med':>7s} "
          f"{'NEES>9.21':>9s} | open sky: {'err med':>7s} {'sig med':>7s} | session bias (n) | local NEES>9.21")
    for s, D in DS.items():
        v = D['valid']; e = np.hypot(*D['err'].T); op = v & ~D['roof'] & (D['since_roof'] >= 60)
        nees = np.sum(D['err'] ** 2, 1) / D['sig'] ** 2
        nees_l = np.sum(D['e_loc'] ** 2, 1) / D['sig'] ** 2
        r = dict(name=NAMES[s], n=int(v.sum()), roof=float(D['roof'][v].mean()),
                 session_bias=D['bias_session'].tolist(), n_open=D['n_open'],
                 nees_local_over=float(np.mean(nees_l[v] > 9.21)),
                 roof_err_median=float(np.median(e[v & D['roof']])) if (v & D['roof']).any() else None,
                 roof_sig_median=float(np.median(D['sig'][v & D['roof']])) if (v & D['roof']).any() else None,
                 err_median=float(np.median(e[v])), err_p95=float(np.percentile(e[v], 95)),
                 sig_median=float(np.median(D['sig'][v])), nees_over=float(np.mean(nees[v] > 9.21)),
                 open_err_median=float(np.median(e[op])) if op.any() else None,
                 open_sig_median=float(np.median(D['sig'][op])) if op.any() else None,
                 open_mean_err=D['err'][op].mean(0).tolist() if op.any() else None)
        if 'num_sv' in D:
            r.update(num_sv_median=float(np.median(D['num_sv'][v])),
                     nlos_frac_median=float(np.nanmedian(D['nlos_frac'][v])),
                     cn0_los=float(np.median(D['cn0_los'])) if D['cn0_los'] else None,
                     cn0_nlos=float(np.median(D['cn0_nlos'])) if D['cn0_nlos'] else None)
        res['sequences'][s] = r
        print(f"{s:5s} {r['n']:4d} {100 * r['roof']:5.0f} {r['err_median']:7.2f} {r['err_p95']:5.1f} "
              f"{r['sig_median']:7.2f} {100 * r['nees_over']:8.0f}% | {r['open_err_median'] or 0:7.2f} "
              f"{r['open_sig_median'] or 0:7.2f} | ({D['bias_session'][0]:+.2f}, {D['bias_session'][1]:+.2f}) "
              f"({D['n_open']}) | {100 * r['nees_local_over']:.0f}%")
    # 1. covariance
    groups = {'all': seqs, 'new': [s for s in seqs if s in NEW]}
    variants = [(k, ms, g) for k, ms in (('err', np.inf), ('e_loc', np.inf), ('e_loc', 4.0)) for g in groups]
    for key, max_sig, gname in variants:
        gs = groups[gname]
        for model in MODELS:
            if gname == 'all' and model.startswith('receiver'):
                continue
            r = loso(DS, model, gs, key, max_sig)
            tag = f'{key}{"" if np.isinf(max_sig) else "_sig<4"}/{gname}/{model}'
            res['covariance'][tag] = r
            print(f'covariance {tag:34s} NLL ' + ' '.join(f"{s}:{r[s]['nll']:.2f}" for s in gs)
                  + ' | cover95 ' + ' '.join(f"{100 * r[s]['cover95']:.0f}" for s in gs)
                  + f" | mean NLL {np.mean([r[s]['nll'] for s in gs]):.3f}")
    # 2a. direction of the error vs the NLOS push (new sequences)
    for s in seqs:
        D = DS[s]
        if 'nlos_push' not in D:
            continue
        e = D['e_loc']; p = D['nlos_push']
        m = D['valid'] & (np.hypot(*e.T) > 2.0) & (np.hypot(*p.T) > 0.3)
        c = np.sum(e[m] * p[m], 1) / (np.hypot(*e[m].T) * np.hypot(*p[m].T))
        res['direction'][s] = dict(n=int(m.sum()), cos_mean=float(np.mean(c)) if m.any() else None,
                                   frac_within_45=float(np.mean(c > np.cos(np.pi / 4))) if m.any() else None)
        print(f"direction {s}: {m.sum()} epochs with |e - session bias|>2 m and NLOS push: mean cos {np.mean(c) if m.any() else np.nan:+.2f}, "
              f"within 45 deg {100 * np.mean(c > 0.707) if m.any() else np.nan:.0f}% (random: 25%)")
        if D['cn0_los']:
            print(f"    C/N0 used LOS {np.median(D['cn0_los']):.0f} dB-Hz (n {len(D['cn0_los'])}), "
                  f"NLOS {np.median(D['cn0_nlos']) if D['cn0_nlos'] else np.nan:.0f} (n {len(D['cn0_nlos'])})")
    # 2b. by place: outdoor 5 m cells, mean error (without the session bias) per sequence
    cells = {}
    for s, D in DS.items():
        k = np.floor(D['ant'][:, :2] / 5.0).astype(int)
        for c in set(map(tuple, k[D['valid']])):
            m = D['valid'] & (k[:, 0] == c[0]) & (k[:, 1] == c[1])
            if m.sum() >= 2 and D['roof'][m].mean() < 0.5:      # outdoor cells
                cells.setdefault(c, {})[s] = (D['e_loc'][m].mean(0), False)
    pairs = {}
    for c, d in cells.items():
        ss = sorted(d)
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                pairs.setdefault((ss[i], ss[j]), []).append((d[ss[i]][0], d[ss[j]][0], d[ss[i]][1] or d[ss[j]][1]))
    for (a, b), L in sorted(pairs.items()):
        ea = np.array([x[0] for x in L]); eb = np.array([x[1] for x in L])
        if len(L) < 5:
            continue
        diff = np.hypot(*(ea - eb).T); mag = 0.5 * (np.hypot(*ea.T) + np.hypot(*eb.T))
        cosv = np.sum(ea * eb, 1) / np.maximum(np.hypot(*ea.T) * np.hypot(*eb.T), 1e-9)
        # how much of b's cell error a's explains: 1 - |eb - ea|^2 / |eb|^2
        expl = 1 - np.sum((eb - ea) ** 2) / np.sum(eb ** 2)
        res['place'][f'{a}-{b}'] = dict(same_session=bool(a in NEW and b in NEW), cells=len(L), diff_median=float(np.median(diff)),
                                        mag_median=float(np.median(mag)), cos_median=float(np.median(cosv)),
                                        explained=float(expl))
        print(f'place {a}-{b}: {len(L)} cells, |ea-eb| median {np.median(diff):.2f} m vs |e| {np.median(mag):.2f}, '
              f'cos median {np.median(cosv):+.2f}, explained {100 * expl:.0f}%')
    # 3. persistence
    for s, D in DS.items():
        r = {}
        for lag in (10, 30, 60):
            j = np.searchsorted(D['t'], D['t'] + lag)
            m = (j < len(D['t'])) & D['valid']
            m[m] &= D['valid'][j[m]]
            for key in ('err', 'e_loc'):
                e0, e1 = D[key][m], D[key][j[m]]
                r[f'{key}_{lag}'] = float(1 - np.sum((e1 - e0) ** 2) / np.sum(e1 ** 2))
        res['persistence'][s] = r
        print(f"persistence {s}: explained by the error lag s before: " + ', '.join(f'{k} s {100 * v:.0f}%' for k, v in r.items()))
    json.dump(res, open(out / 'gnss_predict.json', 'w'), indent=1)
    np.savez(out / 'gnss_predict_epochs.npz', **{f'{s}_{k}': np.asarray(v) for s, D in DS.items()
                                                for k, v in D.items() if k not in ('seq', 'el_sat')
                                                and not isinstance(v, list)})


if __name__ == '__main__':
    main()
