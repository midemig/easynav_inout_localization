"""Final georeference of the map frame: robust 2D rigid fit of both runs' poses to their GPS."""
import numpy as np
from gps_fit import gps_utm, fit_rigid2d
from posegraph import LEVER
from se3 import yaw_of

ORIGIN = np.array([430170.0, 4459530.0])


def gps_pairs(stamps, P, gps, max_sigma=2.5):
    tt = stamps * 1e-9
    gt = gps[:, 0] * 1e-9
    sig = np.sqrt(gps[:, 6])
    sel = (sig < max_sigma) & (gt > tt[0]) & (gt < tt[-1])
    idx = np.searchsorted(tt, gt[sel]).clip(1, len(tt) - 1)
    A = []
    for i, t in zip(idx, gt[sel]):
        a = (t - tt[i - 1]) / (tt[i] - tt[i - 1])
        p = (1 - a) * P[i - 1, :2, 3] + a * P[i, :2, 3]
        th = yaw_of(P[i])
        p = p + np.array([np.cos(th) * LEVER[0] - np.sin(th) * LEVER[1], np.sin(th) * LEVER[0] + np.cos(th) * LEVER[1]])
        A.append(p)
    return np.array(A), gps_utm(gps)[sel] - ORIGIN, sig[sel], gt[sel]


runs = {
    'p03': (np.load('p03_geo.npz')['stamps'], np.load('p03_geo.npz')['poses'], np.load('p03_basic.npz')['gps']),
    'p00': (np.load('p00_ref_M03.npz')['stamps'], np.load('p00_ref_M03.npz')['poses'], np.load('p00_basic.npz')['gps']),
}
pairs = {k: gps_pairs(*v) for k, v in runs.items()}
A = np.concatenate([pairs[k][0] for k in pairs]); B = np.concatenate([pairs[k][1] for k in pairs])
S = np.concatenate([pairs[k][2] for k in pairs])
w = 1.0 / np.maximum(S, 0.7) ** 2
keep = np.ones(len(A), bool)
for it in range(10):
    Rm, t = fit_rigid2d(A[keep], B[keep], w[keep])
    r = np.linalg.norm((Rm @ A.T).T + t - B, axis=1)
    # Cauchy-like reweighting
    c = 2.0
    w = 1.0 / np.maximum(S, 0.7) ** 2 / (1 + (r / c) ** 2)
yaw = np.arctan2(Rm[1, 0], Rm[0, 0])
print('correction: yaw %.3f deg, t = %s' % (np.degrees(yaw), np.round(t, 3)))
C = np.eye(4); C[:2, :2] = Rm; C[:2, 3] = t
np.save('C_M03_to_final.npy', C)
for k, (Ak, Bk, Sk, Tk) in pairs.items():
    d = (Rm @ Ak.T).T + t - Bk
    print('%s: n=%d  mean offset (gps - lidar) = (%.2f, %.2f) m  |.|=%.2f  rms %.2f  median |e| %.2f' % (
        k, len(d), -d[:, 0].mean(), -d[:, 1].mean(), np.linalg.norm(d.mean(0)), np.sqrt((d ** 2).sum(1).mean()), np.median(np.linalg.norm(d, axis=1))))
