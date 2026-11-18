"""Viewpoint cloud of the mapping run with only the scans taken indoors (GNSS sigma > 4 m)."""
import numpy as np
from build_cloud import scan_points_base, T_bl_laser
from scans_io import load_scans
from se3 import inv
import small_gicp

scans = load_scans('p03'); d = np.load('p03_ref_map.npz'); P = d['poses']; st = d['stamps']
gps = np.load('p03_basic.npz')['gps']
sig = np.interp(st * 1e-9, gps[:, 0] * 1e-9, np.sqrt(gps[:, 6]))
indoor = sig > 4.0
print('indoor scans %d of %d' % (indoor.sum(), len(indoor)))
pts, vps = [], []
for k in range(0, len(P), 2):
    if not indoor[k]:
        continue
    D = inv(P[k - 1]) @ P[k] if k > 0 else None
    dt = (st[k] - st[k - 1]) * 1e-9 if k > 0 else 0.1
    p = scan_points_base(scans, k, D, max(dt, 1e-3))
    r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
    p = p[r < 30.0]
    ds = np.asarray(small_gicp.voxelgrid_sampling(p, 0.15).points())[:, :3]
    pw = (P[k, :3, :3] @ ds.T).T + P[k, :3, 3]
    vp = (P[k] @ np.append(T_bl_laser[:3, 3], 1.0))[:3]
    pts.append(pw.astype(np.float32)); vps.append(np.tile(vp, (len(pw), 1)).astype(np.float32))
data = np.concatenate([np.concatenate(pts), np.concatenate(vps)], axis=1).astype(np.float32)
hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
       'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
       'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(data), len(data)))
with open('p03_viewpoints_indoor.pcd', 'wb') as f:
    f.write(hdr.encode()); f.write(data.tobytes())
print('points', len(data))
