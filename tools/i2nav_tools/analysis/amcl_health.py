#!/usr/bin/env python3
"""How well can AMCL's health be estimated online? Indicators of the hosted AMCL of HybridLocalizer
(runs recorded with run_experiment.sh, topics /localizer_node/hybrid/{map_pose,status}) against its
true error (ground truth):

  sigma_part   particle spread: sqrt of the mean of the x, y variances of map_pose
  sigma_yaw    particle spread in yaw
  score        scan-map score of the AMCL estimate (fraction of the scan on occupied voxels);
               low = bad
  score_gap    score at the GNSS estimate minus score at AMCL's (the GNSS fits better)
  slide        HybridLocalizer's odometry consistency (AMCL distance / odometry distance over
               4 s; far from 1 = bad)
  odo_res      |AMCL displacement - odometry displacement| over 4 s (the odometry rotated into the
               map with AMCL's heading at the window's start)
  gnss_d       |AMCL antenna - GNSS fix| / sqrt(sigma_gnss^2 + sigma_amcl^2), every fix
  gnss_d_good  the same, only fixes with a reported deviation under the receiver's 25th percentile
               (very good GNSS)
  gnss_nis     HybridLocalizer's chi-square of the GNSS fix against AMCL + learnt bias

For each: ROC AUC to detect AMCL errors over 0.5 m and 1 m, Spearman correlation, and the delay
with which it flags each failure (threshold at 5 % false alarms on healthy epochs). Also a logistic
combination (leave one run out).

usage: amcl_health.py <gnss_transitions dir> <out dir> <run>:<key> [...]
"""

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

GTD, OUT = sys.argv[1], Path(sys.argv[2])
RUNS = [a.split(':') for a in sys.argv[3:]]
sys.argv = [sys.argv[0], GTD, str(OUT)]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnss_bias as GB  # noqa: E402
import gnss_transitions as G  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
HLW = G.HLW
IND = ('sigma_part', 'sigma_yaw', 'score', 'score_gap', 'slide', 'odo_res', 'gnss_d', 'gnss_d_good',
       'gnss_nis')
LOW_BAD = {'score'}                      # low value = unhealthy


def read_topic(run, topic, typ):
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.LATEST)
    db = sqlite3.connect(str(sorted((HLW / 'runs' / run / 'rec').glob('*.db3'))[0]))
    rows = db.execute("SELECT m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
                      "WHERE t.name = ? ORDER BY m.timestamp", (topic,)).fetchall()
    return [(t * 1e-9, ts.deserialize_cdr(d, typ)) for t, d in rows]


def auc(score, label):
    """ROC AUC of score (higher = more likely bad) for a boolean label."""
    m = np.isfinite(score)
    s, y = score[m], label[m]
    if y.sum() == 0 or (~y).sum() == 0:
        return float('nan')
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # ties: average ranks
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def load_run(run, key):
    ds, seq = key.split('_', 1)
    S = dict(i2nav=G.load_i2nav, urjc=G.load_urjc, sim=G.load_sim)[ds](seq)
    mp = read_topic(run, '/localizer_node/hybrid/map_pose', 'geometry_msgs/msg/PoseWithCovarianceStamped')
    st = read_topic(run, '/localizer_node/hybrid/status', 'std_msgs/msg/Float64MultiArray')
    t = np.array([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for _, m in mp])
    x = np.array([m.pose.pose.position.x for _, m in mp])
    y = np.array([m.pose.pose.position.y for _, m in mp])
    q = [m.pose.pose.orientation for _, m in mp]
    yaw = np.array([math.atan2(2 * (a.w * a.z + a.x * a.y), 1 - 2 * (a.y * a.y + a.z * a.z)) for a in q])
    cov = np.array([m.pose.covariance for _, m in mp])
    keep = np.r_[True, np.diff(t) > 0]
    t, x, y, yaw, cov = t[keep], x[keep], y[keep], yaw[keep], cov[keep]
    sd = np.array([m.data for _, m in st])
    # 1 Hz grid within the ground truth
    tg = np.arange(max(t[0], S['gt_t'][0]) + 1, min(t[-1], S['gt_t'][-1]) - 1, 1.0)
    k = np.clip(np.searchsorted(t, tg), 0, len(t) - 1)
    ax, ay, ayaw = x[k], y[k], yaw[k]
    gx = np.interp(tg, S['gt_t'], S['gt_xyz'][:, 0])
    gy = np.interp(tg, S['gt_t'], S['gt_xyz'][:, 1])
    err = np.hypot(ax - gx, ay - gy)
    F = {}
    F['sigma_part'] = np.sqrt((cov[k, 0] + cov[k, 7]) / 2)
    F['sigma_yaw'] = np.sqrt(np.abs(cov[k, 35]))
    ks = np.clip(np.searchsorted(sd[:, 0], tg), 0, len(sd) - 1)
    F['score'] = sd[ks, 9]
    F['score_gap'] = sd[ks, 10] - sd[ks, 9]
    F['slide'] = np.abs(np.log(np.clip(sd[ks, 22], 1e-3, None)))
    F['gnss_nis'] = sd[ks, 6]
    # odometry consistency over 4 s
    od = S['odom']
    ox, oy = np.interp(tg, od[:, 0], od[:, 1]), np.interp(tg, od[:, 0], od[:, 2])
    oyaw = np.interp(tg, od[:, 0], np.unwrap(od[:, 3]))
    r = np.full(len(tg), np.nan)
    for i in range(4, len(tg)):
        j = i - 4
        th = ayaw[j] - oyaw[j]
        dx, dy = ox[i] - ox[j], oy[i] - oy[j]
        r[i] = math.hypot(ax[i] - ax[j] - (math.cos(th) * dx - math.sin(th) * dy),
                          ay[i] - ay[j] - (math.sin(th) * dx + math.cos(th) * dy))
    F['odo_res'] = r
    # GNSS consistency (the fixes of gnss_transitions, in the map frame, antenna)
    A = np.load(Path(GTD) / f'{key}.npz', allow_pickle=True)
    import yaml
    R = yaml.safe_load(open(Path(GTD) / f'{key}.yaml'))
    ft = A['t'] + S['gt_t'][0] - R['lag']             # the fix's own time (lag removed)
    v = A['valid']
    sh = np.sqrt((A['sig'] ** 2).mean(1))
    lv = S['lever']
    gd = np.full(len(tg), np.nan)
    good = np.full(len(tg), False)
    thr_good = np.percentile(sh[v], 25)
    kf = np.searchsorted(ft, tg)
    for i in range(len(tg)):
        for kk in (kf[i] - 1, kf[i]):
            if 0 <= kk < len(ft) and v[kk] and abs(ft[kk] + R['lag'] - tg[i]) < 0.6:
                antx = ax[i] + math.cos(ayaw[i]) * lv[0] - math.sin(ayaw[i]) * lv[1]
                anty = ay[i] + math.sin(ayaw[i]) * lv[0] + math.cos(ayaw[i]) * lv[1]
                d = math.hypot(A['fix_xy'][kk, 0] - antx, A['fix_xy'][kk, 1] - anty)
                gd[i] = d / math.sqrt(sh[kk] ** 2 + F['sigma_part'][i] ** 2)
                good[i] = sh[kk] <= thr_good
                break
    F['gnss_d'] = gd
    F['gnss_d_good'] = np.where(good, gd, np.nan)
    ctx = A['ctx']
    tc = np.interp(tg, A['t'] + S['gt_t'][0], np.arange(len(ctx))).round().astype(int).clip(0, len(ctx) - 1)
    covered = np.array([ctx[i] == 'covered' for i in tc])
    return dict(t=tg - tg[0], err=err, F=F, covered=covered, name=R['name'] + ' · ' + run)


def evaluate(D):
    out = {}
    err = D['err']
    for thr in (0.5, 1.0):
        lab = err > thr
        row = {}
        for k in IND:
            s = D['F'][k]
            s = -s if k in LOW_BAD else s
            row[k] = auc(s, lab)
        out[f'auc_{thr}'] = row
    out['spearman'] = {k: float(spearmanr(D['F'][k], err, nan_policy='omit').correlation) for k in IND}
    # delays: failure episodes = error crossing 1 m after >= 10 s under 0.7 m
    lab = err > 1.0
    eps = []
    for i in range(10, len(err)):
        if lab[i] and not lab[i - 1] and (err[i - 10:i] < 0.7).all():
            eps.append(i)
    healthy = err < 0.5
    delays = {}
    for k in IND:
        s = D['F'][k]
        s = -s if k in LOW_BAD else s
        h = s[healthy & np.isfinite(s)]
        if len(h) < 30:
            continue
        thr_k = np.percentile(h, 95)
        dl = []
        for i in eps:
            w = np.nonzero(np.isfinite(s[i - 10:i + 60]) & (s[i - 10:i + 60] > thr_k))[0]
            dl.append(float(w[0] - 10) if len(w) else float('nan'))
        delays[k] = dl
    out['episodes'] = [float(D['t'][i]) for i in eps]
    out['delays'] = delays
    out['err_med'] = float(np.median(err))
    out['frac_gt1'] = float(np.mean(err > 1))
    return out


runs = {run: load_run(run, key) for run, key in RUNS}
res = {run: evaluate(D) for run, D in runs.items()}

# logistic combination, leave one run out
from numpy.linalg import lstsq  # noqa: E402


def feats(D):
    X = []
    for k in IND:
        s = np.array(D['F'][k], float)
        s = -s if k in LOW_BAD else s
        if k in ('sigma_part', 'sigma_yaw', 'odo_res', 'gnss_d', 'gnss_d_good', 'gnss_nis', 'slide'):
            s = np.log1p(np.clip(s, 0, None))
        X.append(s)
    X = np.array(X).T
    miss = ~np.isfinite(X)
    X = np.where(miss, 0.0, X)
    return np.c_[X, miss.astype(float)]


def fit_logit(X, y, iters=300, lr=0.5, l2=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1] + 1)
    Zb = np.c_[Z, np.ones(len(Z))]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0]
        w -= lr * g
    return mu, sd, w


comb = {}
for run in runs:
    tr = [r for r in runs if r != run]
    if not tr:
        res[run]['combined'] = dict(auc_1=float('nan'), auc_05=float('nan'))
        runs[run]['p'] = np.full(len(runs[run]['err']), np.nan)
        continue
    X = np.concatenate([feats(runs[r]) for r in tr])
    y = np.concatenate([runs[r]['err'] > 1.0 for r in tr]).astype(float)
    mu, sd, w = fit_logit(X, y)
    Xt = feats(runs[run])
    p = 1 / (1 + np.exp(-np.c_[(Xt - mu) / sd, np.ones(len(Xt))] @ w))
    comb[run] = dict(auc_1=auc(p, runs[run]['err'] > 1.0), auc_05=auc(p, runs[run]['err'] > 0.5))
    res[run]['combined'] = comb[run]
    runs[run]['p'] = p

json.dump(res, open(OUT / 'amcl_health.json', 'w'), indent=1, default=float)
np.savez(OUT / 'amcl_health_series.npz', **{f'{run}__{k}': v for run, D in runs.items()
                                            for k, v in [('t', D['t']), ('err', D['err']), ('p', D['p']),
                                                         ('covered', D['covered'])] +
                                            [(f, D['F'][f]) for f in IND]})
for run, r in res.items():
    print(f"== {runs[run]['name']}: AMCL error median {r['err_med']:.2f} m, >1 m {100 * r['frac_gt1']:.0f} %, "
          f"{len(r['episodes'])} failure episodes")
    print('   AUC >1 m: ' + ', '.join(f"{k} {v:.2f}" for k, v in r['auc_1.0'].items()) +
          f" | combined {r['combined']['auc_1']:.2f}")
    print('   AUC >0.5 m: ' + ', '.join(f"{k} {v:.2f}" for k, v in r['auc_0.5'].items()) +
          f" | combined {r['combined']['auc_05']:.2f}")
    print('   delays (s): ' + ', '.join(f"{k} {np.nanmedian(v) if len(v) and np.isfinite(v).any() else float('nan'):.0f}"
                                         f" ({int(np.isfinite(v).sum())}/{len(v)})" for k, v in r['delays'].items()))
