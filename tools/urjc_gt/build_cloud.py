"""Accumulate deskewed scans with given poses into a global cloud (with viewpoints)."""
import numpy as np
import small_gicp
from se3 import T_from, inv, log, exp_scaled

T_bl_laser = T_from(np.eye(3), [-0.118, 0.0, 0.385 + 0.064])


def scan_points_base(scans, k, D=None, dt=0.1):
    """Scan k in base_link frame (end of sweep), deskewed with relative motion D over dt."""
    seg = scans['pts'][scans['offsets'][k]:scans['offsets'][k + 1]]
    p = (T_bl_laser[:3, :3] @ seg[:, :3].astype(np.float64).T).T + T_bl_laser[:3, 3]
    if D is not None:
        rv, tv = log(D)
        Rs, ts = exp_scaled(rv, tv, seg[:, 3].astype(np.float64) / dt)
        p = np.einsum('nij,nj->ni', Rs, p) + ts
    return p


def accumulate(scans, poses, stamps, voxel=0.1, every=1, max_range=40.0, with_vp=False, chunk=200):
    out, vps = [], []
    acc, accvp = [], []
    for k in range(0, len(poses), every):
        D = inv(poses[k - 1]) @ poses[k] if k > 0 else None
        dt = (stamps[k] - stamps[k - 1]) * 1e-9 if k > 0 else 0.1
        p = scan_points_base(scans, k, D, max(dt, 1e-3))
        r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
        p = p[r < max_range]
        T = poses[k]
        pw = (T[:3, :3] @ p.T).T + T[:3, 3]
        acc.append(pw)
        if with_vp:
            vp = (T @ np.append(T_bl_laser[:3, 3], 1.0))[:3]
            accvp.append(np.tile(vp, (len(pw), 1)))
        if len(acc) >= chunk:
            out.append(np.concatenate(acc)); acc = []
            if with_vp:
                vps.append(np.concatenate(accvp)); accvp = []
    if acc:
        out.append(np.concatenate(acc))
        if with_vp:
            vps.append(np.concatenate(accvp))
    pts = np.concatenate(out)
    if with_vp:
        return pts, np.concatenate(vps)
    ds = small_gicp.voxelgrid_sampling(pts, voxel)
    return np.asarray(ds.points())[:, :3]
