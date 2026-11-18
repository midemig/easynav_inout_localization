"""Minimal SE(3) helpers (recreated 2026-11-10; the original module was lost).

Conventions: T is a 4x4 homogeneous matrix; log(T) -> (rotvec, transvec) with
T = exp([rotvec, transvec]) (translational part is the SE(3) log, i.e. t = V(rotvec) @ transvec).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def T_from(Rm, t):
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv(T):
    Ti = np.eye(4)
    Rt = T[:3, :3].T
    Ti[:3, :3] = Rt
    Ti[:3, 3] = -Rt @ T[:3, 3]
    return Ti


def yaw_of(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


def _skew(w):
    """w: (N,3) -> (N,3,3)."""
    w = np.atleast_2d(w)
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1] = -w[:, 2]; K[:, 0, 2] = w[:, 1]
    K[:, 1, 0] = w[:, 2]; K[:, 1, 2] = -w[:, 0]
    K[:, 2, 0] = -w[:, 1]; K[:, 2, 1] = w[:, 0]
    return K


def _exp_batch(rv, tv):
    """Batched SE(3) exponential. rv, tv: (N,3) -> Rs (N,3,3), ts (N,3)."""
    rv = np.atleast_2d(rv).astype(float); tv = np.atleast_2d(tv).astype(float)
    th = np.linalg.norm(rv, axis=1)
    K = _skew(rv)
    K2 = np.einsum('nij,njk->nik', K, K)
    small = th < 1e-6
    th2 = np.where(small, 1.0, th ** 2)
    a = np.where(small, 1.0 - th ** 2 / 6.0, np.sin(th) / np.where(small, 1.0, th))       # sin/th
    b = np.where(small, 0.5 - th ** 2 / 24.0, (1 - np.cos(th)) / th2)                       # (1-cos)/th^2
    c = np.where(small, 1.0 / 6.0 - th ** 2 / 120.0, (th - np.sin(th)) / (th2 * np.where(small, 1.0, th)))  # (th-sin)/th^3
    I = np.eye(3)[None]
    Rs = I + a[:, None, None] * K + b[:, None, None] * K2
    V = I + b[:, None, None] * K + c[:, None, None] * K2
    ts = np.einsum('nij,nj->ni', V, tv)
    return Rs, ts


def log(T):
    """SE(3) logarithm -> (rotvec (3,), transvec (3,))."""
    Rm = T[:3, :3]; t = T[:3, 3]
    rv = R.from_matrix(Rm).as_rotvec()
    th = np.linalg.norm(rv)
    K = _skew(rv)[0]
    if th < 1e-6:
        Vinv = np.eye(3) - 0.5 * K + K @ K / 12.0
    else:
        Vinv = np.eye(3) - 0.5 * K + (1.0 / th ** 2 - (1 + np.cos(th)) / (2 * th * np.sin(th))) * (K @ K)
    return rv, Vinv @ t


def exp(rv, tv):
    Rs, ts = _exp_batch(rv, tv)
    return T_from(Rs[0], ts[0])


def exp_scaled(rv, tv, s):
    """exp(s_i * [rv, tv]) for each scale s_i -> (Rs (N,3,3), ts (N,3))."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    rv = np.asarray(rv, dtype=float); tv = np.asarray(tv, dtype=float)
    return _exp_batch(s[:, None] * rv[None], s[:, None] * tv[None])


def interp_poses(t_src, T_src, t_query):
    """SE(3) interpolation of poses T_src (N,4,4) at times t_src (sorted) for query times (M,).

    Queries outside [t_src[0], t_src[-1]] are clamped to the end poses. Returns (M,4,4).
    """
    t_src = np.asarray(t_src, dtype=float); t_query = np.atleast_1d(np.asarray(t_query, dtype=float))
    N = len(t_src)
    i1 = np.searchsorted(t_src, t_query, side='right').clip(1, N - 1)
    i0 = i1 - 1
    dt = t_src[i1] - t_src[i0]
    a = np.where(dt > 0, (t_query - t_src[i0]) / np.where(dt > 0, dt, 1.0), 0.0).clip(0.0, 1.0)
    out = np.empty((len(t_query), 4, 4))
    rvs = np.zeros((len(t_query), 3)); tvs = np.zeros((len(t_query), 3))
    for j, (k0, k1) in enumerate(zip(i0, i1)):
        rv, tv = log(inv(T_src[k0]) @ T_src[k1])
        rvs[j] = rv; tvs[j] = tv
    Rs, ts = _exp_batch(a[:, None] * rvs, a[:, None] * tvs)
    D = np.tile(np.eye(4), (len(t_query), 1, 1))
    D[:, :3, :3] = Rs; D[:, :3, 3] = ts
    out = np.einsum('nij,njk->nik', T_src[i0], D)
    return out
