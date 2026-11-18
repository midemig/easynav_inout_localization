"""Final map frame: georeference correction + z offset (lower floor ground at z=0).

Writes final poses for both runs and a PointWithViewpoint PCD of the mapping run (p03).
"""
import numpy as np
from pyproj import Proj
from build_cloud import scan_points_base, T_bl_laser
from scans_io import load_scans
from se3 import inv
import small_gicp

ORIGIN = np.array([430170.0, 4459530.0])
C = np.load('C_M03_to_final.npy')
p00 = np.load('p00_ref_M03.npz')
Z_SHIFT = -(p00['poses'][:50, 2, 3].mean() - 0.110)  # base_link 0.11 m over the ground
F = C.copy(); F[2, 3] += Z_SHIFT
print('z shift %.3f' % Z_SHIFT)
np.save('F_M03_to_map.npy', F)
for name, src in [('p00', 'p00_ref_M03.npz'), ('p03', 'p03_geo.npz')]:
    d = np.load(src)
    P = np.einsum('ij,njk->nik', F, d['poses'])
    np.savez(name + '_ref_map.npz', stamps=d['stamps'], poses=P)
    print(name, 'start', np.round(P[0, :3, 3], 2), 'end', np.round(P[-1, :3, 3], 2))
lat, lon = Proj(proj='utm', zone=30, ellps='WGS84')(ORIGIN[0], ORIGIN[1], inverse=True)
print('origin lat %.9f lon %.9f' % (lat, lon))
basic = np.load('p00_basic.npz')
print('gps mean altitude (good fixes) %.2f' % basic['gps'][np.sqrt(basic['gps'][:, 6]) < 2.5, 5].mean())

# Viewpoint cloud of the mapping run, every 2nd scan, 0.15 m per scan
scans = load_scans('p03'); d = np.load('p03_ref_map.npz'); P = d['poses']; st = d['stamps']
pts, vps = [], []
for k in range(0, len(P), 2):
    D = inv(P[k - 1]) @ P[k] if k > 0 else None
    dt = (st[k] - st[k - 1]) * 1e-9 if k > 0 else 0.1
    p = scan_points_base(scans, k, D, max(dt, 1e-3))
    r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
    p = p[r < 30.0]
    ds = np.asarray(small_gicp.voxelgrid_sampling(p, 0.15).points())[:, :3]
    pw = (P[k, :3, :3] @ ds.T).T + P[k, :3, 3]
    vp = (P[k] @ np.append(T_bl_laser[:3, 3], 1.0))[:3]
    pts.append(pw.astype(np.float32)); vps.append(np.tile(vp, (len(pw), 1)).astype(np.float32))
pts = np.concatenate(pts); vps = np.concatenate(vps)
data = np.concatenate([pts, vps], axis=1).astype(np.float32)
hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
       'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
       'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(data), len(data)))
with open('p03_viewpoints.pcd', 'wb') as f:
    f.write(hdr.encode()); f.write(data.tobytes())
print('viewpoint cloud', len(data))
