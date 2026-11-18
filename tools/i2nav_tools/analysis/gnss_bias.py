#!/usr/bin/env python3
"""Directional GNSS biases that persist over a time window, their relation to the surroundings
(blocked sky, nearby walls, trees) and whether they can be predicted or estimated to compensate
them (environment model from the 3D map, a map-based localizer such as AMCL, wheel odometry).

For each sequence analysed by gnss_transitions.py:
- per epoch: the error vector e (fix - true antenna), and the surroundings of the true antenna
  position from the 3D map: the sky mask (highest obstruction elevation per 10 deg azimuth sector,
  from structures over 2.5 m above the ground and more than 2 m away),
  the blocked-sky vector B = mean_k sin(mask_k) u_k (towards the blocked side, |B| <= 1), the open
  sky fraction and the nearest wall (normal pointing to the antenna, distance, elevation);
- persistence: autocorrelation of the error components and correlation time;
- windows of W s (10, 30, 60): mean error (bias), its share of the mean squared error, the
  direction consistency (|mean e| / mean |e|), the principal axis of the error covariance;
- direction vs surroundings: angle between the window bias and -B (away from the blocked side)
  and the wall normal;
- compensation: (a) environment model b = K B (2x2, leave-one-sequence-out); (b) bias learnt from
  a map-based reference (ground truth + 0.3 m noise, as a healthy AMCL, only outside cover) with
  an exponential average, used h s later (the reference lost); (c) the real AMCL runs where a
  recording exists (runs/<run>/rec);
  (d) odometry: the change of the bias over 10 s from the fixes' displacement minus the
  odometry's;
- covariance models: reported, scaled, anisotropic along the predicted bias direction, and
  bias-compensated; their consistency (NEES) and likelihood.

usage: gnss_bias.py <gnss_transitions dir> <out dir>
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gnss_transitions as G  # noqa: E402

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
N_AZ = 36
GROUND = {'i2nav': 0.0, 'urjc': 0.11, 'fp': 1.85, 'sim': 0.0}      # gt frame height over the ground
ANT_H = {'urjc': 1.0}                                   # antenna over the ground (not calibrated)
WINDOWS = (10, 30, 60)
NEES99 = 9.21
rng = np.random.default_rng(0)


def load(key):
    R = yaml.safe_load(open(D / f'{key}.yaml'))
    A = dict(np.load(D / f'{key}.npz', allow_pickle=True))
    ds, seq = key.split('_', 1)
    S = dict(i2nav=G.load_i2nav, urjc=G.load_urjc, fp=G.load_fp, sim=G.load_sim)[ds](seq)
    if S['gt_R'] is not None:
        S['_slerp'] = Slerp(S['gt_t'], S['gt_R'])
    else:
        S['_yaw'] = G.yaw_from_motion(S['gt_t'], S['gt_xyz'])
    t_abs = A['t'] + S['gt_t'][0]
    ant, base = G.antenna_at(S, t_abs + R['lag'])
    ground = base[:, 2] - GROUND[ds]
    if ds == 'urjc':
        ant_z = ground + ANT_H[ds]
    elif ds == 'fp':
        ant_z = base[:, 2] + 0.2                       # antennas on top of the sensor head
    else:
        ant_z = ant[:, 2]                              # calibrated lever arm
    # heading of the robot
    if S['gt_R'] is not None:
        hx = S['_slerp'](np.clip(t_abs, S['gt_t'][0], S['gt_t'][-1])).apply([1.0, 0, 0])
        yaw = np.arctan2(hx[:, 1], hx[:, 0])
    else:
        yaw = np.interp(t_abs, S['gt_t'], S['_yaw'])
    return R, A, S, dict(ds=ds, seq=seq, t_abs=t_abs, ant=ant[:, :2], ant_z=ant_z,
                         ground=ground, yaw=yaw)


def surroundings(S, E):
    """Sky mask, blocked-sky vector, open fraction and nearest wall at every epoch."""
    pts = S['pts']
    gt = np.c_[E['ant'], E['ground']]
    tr = cKDTree(gt[:, :2])
    d, j = tr.query(pts[:, :2])
    near = d < 70
    pts, d, j = pts[near], d[near], j[near]
    k15 = np.unique(np.floor(pts / 0.15).astype(np.int64), axis=0, return_index=True)[1]
    from gnss_wall import wall_columns
    wall_xy, wall_top = wall_columns(pts[k15], gt)
    # sky mask: structures over 2.5 m above the ground (buildings, trees, roofs), not cars,
    # people or the robot itself
    k4 = np.unique(np.floor(pts / 0.3).astype(np.int64), axis=0, return_index=True)[1]
    keep = pts[k4, 2] - gt[j[k4], 2] > 2.5
    p = pts[k4][keep]
    tree = cKDTree(p[:, :2])
    wtree = cKDTree(wall_xy) if len(wall_xy) else None
    n = len(E['ant'])
    mask = np.zeros((n, N_AZ))
    wall_n = np.full((n, 2), np.nan)
    wall_d = np.full(n, np.nan)
    wall_e = np.full(n, np.nan)
    ang = (np.arange(N_AZ) + 0.5) * 2 * np.pi / N_AZ
    U = np.stack([np.sin(ang), np.cos(ang)], 1)           # azimuth from north, clockwise: (E, N)
    for i in range(n):
        a = E['ant'][i]
        az_ = E['ant_z'][i]
        idx = tree.query_ball_point(a, 50.0)
        if idx:
            q = p[idx]
            dz = q[:, 2] - az_
            dd = np.hypot(q[:, 0] - a[0], q[:, 1] - a[1])
            up = (dz > 0.3) & (dd > 2.0)
            if up.any():
                el = np.degrees(np.arctan2(dz[up], dd[up]))
                az = (np.degrees(np.arctan2(q[up, 0] - a[0], q[up, 1] - a[1])) + 360) % 360
                np.maximum.at(mask[i], (az // (360 / N_AZ)).astype(int) % N_AZ, el)
        if wtree is not None:
            d0, k = wtree.query(a)
            if d0 < 30:
                nb = wtree.query_ball_point(wall_xy[k], 4.0)
                if len(nb) >= 6:
                    xy = wall_xy[nb]
                    c = xy.mean(0)
                    w, v = np.linalg.eigh(np.cov((xy - c).T))
                    if 1 - w[0] / max(w[1], 1e-9) > 0.85:
                        tg = v[:, 1]
                        nrm = np.array([-tg[1], tg[0]])
                        if nrm @ (a - c) < 0:
                            nrm = -nrm
                        wall_n[i] = nrm
                        wall_d[i] = abs(nrm @ (a - c))
                        h = np.median(wall_top[nb]) - (az_ - E['ground'][i])
                        wall_e[i] = math.degrees(math.atan2(h, max(wall_d[i], 0.1)))
    B = (np.sin(np.radians(mask))[:, :, None] * U[None]).mean(1)
    return dict(mask=mask, B=B, open=(mask < 15).mean(1), wall_n=wall_n, wall_d=wall_d,
                wall_e=wall_e)


def acf_time(t, e, valid, max_lag=120):
    """Autocorrelation of each error component (demeaned per sequence) on a 1 s grid; the lag
    where it falls under 1/e."""
    tg = np.arange(t[0], t[-1], 1.0)
    out = []
    for c in range(2):
        x = np.interp(tg, t[valid], e[valid, c])
        ok = np.interp(tg, t, valid.astype(float)) > 0.5
        x = np.where(ok, x - x[ok].mean(), np.nan)
        r = []
        for L in range(max_lag + 1):
            a, b = x[:len(x) - L], x[L:]
            m = np.isfinite(a) & np.isfinite(b)
            r.append(np.sum(a[m] * b[m]) / np.sqrt(np.sum(a[m] ** 2) * np.sum(b[m] ** 2))
                     if m.sum() > 30 else np.nan)
        out.append(np.array(r))
    r = np.nanmean(np.array(out), 0)
    below = np.nonzero(r < 1 / math.e)[0]
    return r, float(below[0]) if len(below) else float(max_lag)


def windows(t, e, valid, env, ctx, W):
    rate = np.sum(valid) / max(t[valid][-1] - t[valid][0], 1)
    rows = []
    for t0 in np.arange(t[0], t[-1] - W, W / 2):
        m = valid & (t >= t0) & (t < t0 + W)
        if m.sum() < 0.6 * W * rate:
            continue
        ew = e[m]
        mu = ew.mean(0)
        C = np.cov(ew.T) if len(ew) > 2 else np.eye(2) * np.nan
        ms = np.mean(np.sum(ew ** 2, 1))
        w, v = np.linalg.eigh(C)
        wn = env['wall_n'][m]
        has_wall = np.isfinite(wn[:, 0]).mean() > 0.7
        nmean = np.nanmean(wn, 0) if has_wall else np.array([np.nan, np.nan])
        if has_wall:
            nmean /= np.linalg.norm(nmean)
        cvals, cnt = np.unique(ctx[m], return_counts=True)
        rows.append(dict(
            t0=float(t0), n=int(m.sum()), mx=float(mu[0]), my=float(mu[1]), mag=float(np.hypot(*mu)),
            rms=float(math.sqrt(ms)), bias_frac=float((mu @ mu) / ms),
            consist=float(np.hypot(*mu) / np.mean(np.hypot(*ew.T))),
            ax=float(math.atan2(v[1, 1], v[0, 1])), aniso=float(math.sqrt(max(w[1], 1e-9) / max(w[0], 1e-9))),
            Bx=float(env['B'][m, 0].mean()), By=float(env['B'][m, 1].mean()),
            open=float(env['open'][m].mean()), wnx=float(nmean[0]), wny=float(nmean[1]),
            wd=float(np.nanmean(env['wall_d'][m])) if has_wall else float('nan'),
            ctx=str(cvals[np.argmax(cnt)])))
    return rows


def ema_bias(t, e, avail, tau, noise=0.3):
    """Bias learnt from a reference (true antenna + noise): exponential average of fix - reference
    over the epochs where the reference is available. Returns, per epoch, the estimate and the
    time of its last update."""
    est = np.full((len(t), 2), np.nan)
    last = np.full(len(t), np.nan)
    b, tl = None, None
    for i in range(len(t)):
        if avail[i]:
            z = e[i] + rng.normal(0, noise, 2)
            if b is None:
                b = z.copy()
            else:
                a = 1 - math.exp(-(t[i] - tl) / tau)
                b = b + a * (z - b)
            tl = t[i]
        if b is not None:
            est[i], last[i] = b, tl
    return est, last


def delayed(t, est_fn_t, est, h):
    """The estimate available h s earlier."""
    k = np.searchsorted(t, t - h, side='right') - 1
    out = np.full_like(est, np.nan)
    ok = k >= 0
    out[ok] = est[k[ok]]
    return out


def nees_of(e, C):
    det = C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2
    inv = np.stack([np.stack([C[:, 1, 1], -C[:, 0, 1]], 1), np.stack([-C[:, 1, 0], C[:, 0, 0]], 1)], 1) / det[:, None, None]
    q = np.einsum('ni,nij,nj->n', e, inv, e)
    nll = 0.5 * q + 0.5 * np.log(det) + math.log(2 * math.pi)
    return q, nll


def load_map_odom(run_dir):
    """map -> odom of a recorded run (rec/*.db3): (stamp, x, y, yaw), sorted."""
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    rec = Path(run_dir) / 'rec'
    if not rec.exists() or not list(rec.glob('*.db3')):
        return np.zeros((0, 4))
    ts = get_typestore(Stores.LATEST)
    out = []
    if (rec / 'metadata.yaml').exists():
        with Reader(rec) as r:
            msgs = [raw for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == '/tf'])]
    else:                                         # recorder stopped before writing its metadata
        import sqlite3
        db = sqlite3.connect(str(sorted(rec.glob('*.db3'))[0]))
        msgs = [row[0] for row in db.execute(
            "SELECT m.data FROM messages m JOIN topics t ON m.topic_id = t.id WHERE t.name = '/tf'")]
    for raw in msgs:
        if True:
            for tr in ts.deserialize_cdr(raw, 'tf2_msgs/msg/TFMessage').transforms:
                if tr.header.frame_id == 'map' and tr.child_frame_id == 'odom':
                    q = tr.transform.rotation
                    out.append((tr.header.stamp.sec + 1e-9 * tr.header.stamp.nanosec,
                                tr.transform.translation.x, tr.transform.translation.y,
                                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
    a = np.array(out).reshape(-1, 4)
    return a[np.argsort(a[:, 0], kind='stable')]


def amcl_track(ds, seq, S, E, lag, run):
    """Real AMCL output at the epochs (antenna position), from a recorded run: its map -> odom
    composed with the odometry."""
    mo = load_map_odom(G.HLW / 'runs' / run)
    if len(mo) == 0 or S['odom'] is None:
        return None
    o = S['odom']
    tq = E['t_abs'] + lag
    ox, oy = np.interp(tq, o[:, 0], o[:, 1]), np.interp(tq, o[:, 0], o[:, 2])
    oyaw = np.interp(tq, o[:, 0], np.unwrap(o[:, 3]))
    k = np.searchsorted(mo[:, 0], tq, side='right') - 1
    ok = k >= 0
    k = k.clip(0)
    c, s_ = np.cos(mo[k, 3]), np.sin(mo[k, 3])
    x = mo[k, 1] + c * ox - s_ * oy
    y = mo[k, 2] + s_ * ox + c * oy
    yaw = mo[k, 3] + oyaw
    lv = S['lever']
    ax = x + np.cos(yaw) * lv[0] - np.sin(yaw) * lv[1]
    ay = y + np.sin(yaw) * lv[0] + np.cos(yaw) * lv[1]
    return np.c_[ax, ay], ok & (tq - mo[k, 0] < 2.0)


AMCL_RUNS = {'urjc_prueba_00': 'amcl_gyro', 'i2nav_parking00': 'amcl_i2nav_parking00',
             'i2nav_building01': 'amcl_i2nav_building01', 'urjc_prueba_03': 'amcl_p03_full'}


def main():
    keys = sorted(p.stem for p in D.glob('*.yaml'))
    allw = {W: [] for W in WINDOWS}
    per = {}
    ep_rows = []
    for key in keys:
        R, A, S, E = load(key)
        env = surroundings(S, E)
        t, e, v = A['t'], A['err'], A['valid']
        ctx = A['ctx']
        r_acf, tau_c = acf_time(t, e, v)
        res = dict(name=R['name'], ds=E['ds'], tau_c=tau_c, acf=r_acf[:61].tolist())
        for W in WINDOWS:
            ws = windows(t, e, v, env, ctx, W)
            for w in ws:
                w['seq'] = R['name']
                w['ds'] = E['ds']
            allw[W] += ws
        # odometry: change of the bias over 10 s vs fixes minus odometry displacement
        if S['odom'] is not None and len(S['odom']):
            od = S['odom']
            ta = E['t_abs']
            ox = np.interp(ta, od[:, 0], od[:, 1])
            oy = np.interp(ta, od[:, 0], od[:, 2])
            oyaw = np.interp(ta, od[:, 0], np.unwrap(od[:, 3]))
            k10 = np.searchsorted(t, t - 10.0)
            ok = v & (k10 > 0) & v[np.clip(k10, 0, len(t) - 1)] & (ta > od[0, 0]) & (ta < od[-1, 0])
            ok &= np.abs(t[np.clip(k10, 0, len(t) - 1)] - (t - 10)) < 1.0
            i = np.nonzero(ok)[0]
            j = k10[i]
            dfix = A['fix_xy'][i] - A['fix_xy'][j]
            # odometry displacement rotated into the map with the heading at j (map heading =
            # odometry heading + offset, the offset known from the true heading at j)
            dth = E['yaw'][j] - oyaw[j]
            dx, dy = ox[i] - ox[j], oy[i] - oy[j]
            dodo = np.c_[np.cos(dth) * dx - np.sin(dth) * dy, np.sin(dth) * dx + np.cos(dth) * dy]
            # the antenna's lever arm turns with the robot: add its displacement
            lv = S['lever'][:2]
            def lev(yw):
                return np.c_[np.cos(yw) * lv[0] - np.sin(yw) * lv[1], np.sin(yw) * lv[0] + np.cos(yw) * lv[1]]
            dodo += lev(E['yaw'][i]) - lev(E['yaw'][j])
            db_est = dfix - dodo
            db_true = e[i] - e[j]
            res['odo_db'] = dict(n=int(len(i)), est=db_est.tolist(), true=db_true.tolist())
        per[key] = res
        for i in np.nonzero(v)[0]:
            ep_rows.append((key, E['ds'], t[i], e[i, 0], e[i, 1], A['sig'][i, 0], A['sig'][i, 1],
                            env['B'][i, 0], env['B'][i, 1], env['open'][i], ctx[i]))
        # bias learnt from a reference (simulated healthy AMCL) and used h s later
        avail = v & (ctx != 'covered')
        comp = {}
        for tau in (10.0, 30.0):
            est, last = ema_bias(t, e, avail, tau)
            for h in (0, 5, 10, 30, 60, 120):
                bd = delayed(t, None, est, h) if h else est
                m = v & np.isfinite(bd[:, 0])
                r0 = np.sqrt(np.mean(np.sum(e[m] ** 2, 1)))
                r1 = np.sqrt(np.mean(np.sum((e[m] - bd[m]) ** 2, 1)))
                comp[f'{tau:.0f}_{h}'] = (r0, r1, int(m.sum()))
        res['comp_sim'] = comp
        # the bias learnt outdoors, used during the next indoor stretch
        est, last = ema_bias(t, e, avail, 30.0)
        m = v & (ctx == 'covered') & np.isfinite(est[:, 0])
        if m.sum() > 10:
            res['comp_covered'] = (float(np.sqrt(np.mean(np.sum(e[m] ** 2, 1)))),
                                   float(np.sqrt(np.mean(np.sum((e[m] - est[m]) ** 2, 1)))), int(m.sum()))
        # real AMCL
        tr = amcl_track(E['ds'], E['seq'], S, E, R['lag'], AMCL_RUNS[key]) if key in AMCL_RUNS else None
        if tr is not None:
            axy, aok = tr
            truth = A['fix_xy'] - e
            aerr = np.hypot(*(axy - np.where(np.isfinite(truth), truth, np.nan)).T)
            zr = A['fix_xy'] - axy                      # fix - AMCL antenna
            av = v & aok & np.isfinite(zr[:, 0]) & (ctx != 'covered')
            est = np.full((len(t), 2), np.nan)
            b, tl = None, None
            for i in range(len(t)):
                if av[i]:
                    b = zr[i].copy() if b is None else b + (1 - math.exp(-(t[i] - tl) / 30.0)) * (zr[i] - b)
                    tl = t[i]
                if b is not None:
                    est[i] = b
            out = {}
            for h in (0, 10, 30):
                bd = delayed(t, None, est, h) if h else est
                m = v & np.isfinite(bd[:, 0])
                out[h] = (float(np.sqrt(np.mean(np.sum(e[m] ** 2, 1)))),
                          float(np.sqrt(np.mean(np.sum((e[m] - bd[m]) ** 2, 1)))), int(m.sum()))
            res['comp_amcl'] = dict(amcl_err_med=float(np.nanmedian(aerr[aok])), by_h=out)
        print(f"{R['name']}: tau_c {tau_c:.0f} s, windows(30 s) {sum(1 for w in allw[30] if w['seq'] == R['name'])}, "
              f"sim comp tau30 h0 {comp['30_0'][0]:.2f}->{comp['30_0'][1]:.2f} m"
              + (f", AMCL h0 {res['comp_amcl']['by_h'][0][0]:.2f}->{res['comp_amcl']['by_h'][0][1]:.2f} m"
                 if 'comp_amcl' in res else ''), flush=True)
        np.savez(OUT / f'{key}_env.npz', B=env['B'], open=env['open'], wall_n=env['wall_n'],
                 wall_d=env['wall_d'], wall_e=env['wall_e'], mask=env['mask'].astype(np.float32))

    # ------------------------------------------------ environment model (leave one sequence out)
    E_ = np.array([r[2:10] for r in ep_rows], float)   # t, ex, ey, sx, sy, Bx, By, open
    seqk = np.array([r[0] for r in ep_rows])
    dsk = np.array([r[1] for r in ep_rows])
    ctxk = np.array([r[10] for r in ep_rows])
    e = E_[:, 1:3]
    sig = E_[:, 3:5]
    B = E_[:, 5:7]
    pred = np.zeros_like(e)
    Kall = {}
    for k in np.unique(seqk):
        tr = (seqk != k)
        X, Y = B[tr], e[tr]
        K = np.linalg.lstsq(X, Y, rcond=None)[0]      # e ~ B K
        pred[~tr] = B[~tr] @ K
        Kall[k] = K.tolist()
    Kglob = np.linalg.lstsq(B, e, rcond=None)[0]

    # ------------------------------------------------ covariance models
    models = {}
    Crep = np.zeros((len(e), 2, 2))
    Crep[:, 0, 0], Crep[:, 1, 1] = sig[:, 0] ** 2, sig[:, 1] ** 2
    q, nll = nees_of(e, Crep)
    models['reportada'] = (q, nll, e)
    # scaled (LOSO): c^2 so that the mean NEES of the other sequences is 2
    qs = np.zeros(len(e))
    nlls = np.zeros(len(e))
    for k in np.unique(seqk):
        tr = seqk != k
        c2 = np.mean(q[tr]) / 2
        qq, nn = nees_of(e[~tr], Crep[~tr] * c2)
        qs[~tr], nlls[~tr] = qq, nn
    models['reportada escalada'] = (qs, nlls, e)
    # anisotropic: scaled reported + extra variance along the predicted bias direction (|pred|^2)
    qa = np.zeros(len(e))
    nla = np.zeros(len(e))
    for k in np.unique(seqk):
        tr = seqk != k
        best = None
        for c2 in np.geomspace(0.3, 30, 25):
            for g in (0.5, 1.0, 2.0, 4.0):
                C = Crep[tr] * c2 + g * np.einsum('ni,nj->nij', pred[tr], pred[tr])
                _, nn = nees_of(e[tr], C)
                if best is None or nn.mean() < best[0]:
                    best = (nn.mean(), c2, g)
        _, c2, g = best
        C = Crep[~tr] * c2 + g * np.einsum('ni,nj->nij', pred[~tr], pred[~tr])
        qq, nn = nees_of(e[~tr], C)
        qa[~tr], nla[~tr] = qq, nn
    models['anisótropa (entorno)'] = (qa, nla, e)
    # environment-compensated: e - pred with scaled reported covariance
    ec = e - pred
    qe0, _ = nees_of(ec, Crep)
    qc = np.zeros(len(e))
    nlc = np.zeros(len(e))
    for k in np.unique(seqk):
        tr = seqk != k
        c2 = np.mean(qe0[tr]) / 2
        qq, nn = nees_of(ec[~tr], Crep[~tr] * c2)
        qc[~tr], nlc[~tr] = qq, nn
    models['compensada (entorno)'] = (qc, nlc, ec)
    # reference-compensated (simulated AMCL, tau 30 s, h = 0 and 10 s): computed per sequence
    for h in (0, 10):
        e_c = np.full_like(e, np.nan)
        for k in np.unique(seqk):
            m = seqk == k
            t = E_[m, 0]
            avail = ctxk[m] != 'covered'
            est, _ = ema_bias(t, e[m], avail, 30.0)
            bd = delayed(t, None, est, h) if h else est
            e_c[m] = e[m] - np.where(np.isfinite(bd), bd, 0.0)
        q0, _ = nees_of(e_c, Crep)
        qr = np.zeros(len(e))
        nlr = np.zeros(len(e))
        for k in np.unique(seqk):
            tr = seqk != k
            c2 = np.mean(q0[tr]) / 2
            qq, nn = nees_of(e_c[~tr], Crep[~tr] * c2)
            qr[~tr], nlr[~tr] = qq, nn
        models[f'compensada (AMCL, {h} s)'] = (qr, nlr, e_c)

    cov_stats = {}
    for name, (qq, nn, ee) in models.items():
        row = {}
        for ds in ('all', 'urjc', 'i2nav', 'fp'):
            m = np.ones(len(qq), bool) if ds == 'all' else dsk == ds
            row[ds] = dict(rms=float(np.sqrt(np.mean(np.sum(ee[m] ** 2, 1)))),
                           nees_mean=float(np.mean(qq[m])), nees_med=float(np.median(qq[m])),
                           over=float(np.mean(qq[m] > NEES99)), nll=float(np.mean(nn[m])))
        cov_stats[name] = row

    # environment model fit quality
    env_fit = {}
    for ds in ('all', 'urjc', 'i2nav', 'fp'):
        m = np.ones(len(e), bool) if ds == 'all' else dsk == ds
        ss = np.sum((e[m] - e[m].mean(0)) ** 2)
        env_fit[ds] = dict(r2=float(1 - np.sum((e[m] - pred[m]) ** 2) / ss),
                           rms0=float(np.sqrt(np.mean(np.sum(e[m] ** 2, 1)))),
                           rms1=float(np.sqrt(np.mean(np.sum((e[m] - pred[m]) ** 2, 1)))))

    json.dump(dict(per=per, windows={str(W): allw[W] for W in WINDOWS}, cov=cov_stats,
                   env_fit=env_fit, K=Kglob.tolist(), K_loso=Kall),
              open(OUT / 'bias.json', 'w'), default=float)
    np.savez(OUT / 'bias_epochs.npz', t=E_[:, 0], e=e, sig=sig, B=B, open=E_[:, 7], pred=pred,
             seq=seqk, ds=dsk, ctx=ctxk)
    print(json.dumps(dict(env_fit=env_fit, K=Kglob.tolist()), indent=1))
    for name, row in cov_stats.items():
        print(name, {k: {a: round(b, 2) for a, b in v.items()} for k, v in row.items() if k == 'all'})


if __name__ == '__main__':
    main()
