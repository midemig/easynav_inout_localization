"""Viewpoint clouds of the URJC campus map: the two_floors mapping run (p03_viewpoints*.pcd, map
frame) plus the 2026-11-13 GPS sequences at their reference poses (<s>_ref_map.npz, from
posegraph_north.py), every 3rd scan, 0.15 m per scan, 30 m range (as make_final.py).

  urjc_campus_viewpoints.pcd          everything (NavMap and Bonxai of the whole campus)
  urjc_campus_viewpoints_indoor.pcd   only the scans taken indoors (GNSS sigma > 4 m), with
                                      p03_viewpoints_indoor.pcd (the AMCL map of the indoor scenario)
usage: python3 -P make_campus_map.py gi1 gi2 gb1 gc1
"""
import sys
import numpy as np
import small_gicp
from build_cloud import scan_points_base, T_bl_laser
from scans_io import load_scans
from se3 import inv


def read_vp(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'DATA binary\n') + len(b'DATA binary\n')
    return np.frombuffer(raw[i:], dtype='<f4').reshape(-1, 6)


def write_vp(path, data):
    data = np.ascontiguousarray(data, dtype=np.float32)
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
           'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
           'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(data), len(data)))
    with open(path, 'wb') as f:
        f.write(hdr.encode()); f.write(data.tobytes())
    print(path, len(data), flush=True)


full, indoor = [read_vp('p03_viewpoints.pcd')], [read_vp('p03_viewpoints_indoor.pcd')]
for s in sys.argv[1:]:
    scans = load_scans(s); d = np.load(s + '_ref_map.npz'); P = d['poses']; st = d['stamps']
    gps = np.load(s + '_basic.npz')['gps']
    sig = np.interp(st * 1e-9, gps[:, 0] * 1e-9, np.sqrt(gps[:, 6]))
    n_in = 0
    for k in range(0, len(P), 3):
        D = inv(P[k - 1]) @ P[k] if k > 0 else None
        dt = (st[k] - st[k - 1]) * 1e-9 if k > 0 else 0.1
        p = scan_points_base(scans, k, D, max(dt, 1e-3))
        r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
        ds = np.asarray(small_gicp.voxelgrid_sampling(p[r < 30.0], 0.15).points())[:, :3]
        pw = (P[k, :3, :3] @ ds.T).T + P[k, :3, 3]
        vp = (P[k] @ np.append(T_bl_laser[:3, 3], 1.0))[:3]
        rows = np.concatenate([pw, np.tile(vp, (len(pw), 1))], 1).astype(np.float32)
        full.append(rows)
        if sig[k] > 4.0:
            indoor.append(rows); n_in += 1
    print('%s: %d scans, %d indoor' % (s, len(range(0, len(P), 3)), n_in), flush=True)
write_vp('urjc_campus_viewpoints.pcd', np.concatenate(full))
write_vp('urjc_campus_viewpoints_indoor.pcd', np.concatenate(indoor))
