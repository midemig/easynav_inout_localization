"""Rigid 2D fit (yaw, tx, ty) of a trajectory to GPS (UTM), and GPS latency estimation."""
import sys
import numpy as np
from pyproj import Proj

UTM = Proj(proj='utm', zone=30, ellps='WGS84')


def gps_utm(gps):
    e, n = UTM(gps[:, 4], gps[:, 3])
    return np.stack([e, n], axis=1)


def fit_rigid2d(A, B, w=None):
    """Find R, t minimizing sum w |R A + t - B|^2."""
    if w is None:
        w = np.ones(len(A))
    w = w / w.sum()
    ca = (w[:, None] * A).sum(0); cb = (w[:, None] * B).sum(0)
    H = ((A - ca) * w[:, None]).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    Rm = Vt.T @ U.T
    if np.linalg.det(Rm) < 0:
        Vt[1] *= -1; Rm = Vt.T @ U.T
    t = cb - Rm @ ca
    return Rm, t


def fit_traj(traj_t, traj_xy, gps, max_sigma=2.5, delay=0.0, iters=3, gate=3.0):
    g_t = gps[:, 0] * 1e-9 - delay           # receive time minus latency = measurement time
    sig = np.sqrt(gps[:, 6])
    sel = (sig < max_sigma) & (g_t > traj_t[0]) & (g_t < traj_t[-1])
    G = gps_utm(gps)[sel]
    A = np.stack([np.interp(g_t[sel], traj_t, traj_xy[:, i]) for i in range(2)], axis=1)
    w = 1.0 / sig[sel] ** 2
    keep = np.ones(len(A), bool)
    for _ in range(iters):
        Rm, t = fit_rigid2d(A[keep], G[keep], w[keep])
        res = np.linalg.norm((Rm @ A.T).T + t - G, axis=1)
        keep = res < gate * np.maximum(sig[sel], 1.0)
    rms = np.sqrt(np.mean(res[keep] ** 2))
    return Rm, t, rms, res, sel, keep


if __name__ == '__main__':
    name = sys.argv[1]
    lio = np.load(name + '_lio.npz'); basic = np.load(name + '_basic.npz')
    tt = lio['stamps'] * 1e-9; xy = lio['poses'][:, :2, 3]
    gps = basic['gps']
    for d in [-0.5, -0.25, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5]:
        Rm, t, rms, res, sel, keep = fit_traj(tt, xy, gps, delay=d)
        print('%s delay %.2f  rms %.3f m  n %d/%d  yaw %.2f deg' % (name, d, rms, keep.sum(), len(keep), np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0]))))
