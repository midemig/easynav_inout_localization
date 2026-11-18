"""Extract lidar scans (voxel-downsampled, with per-point relative time) into an npz."""
import sys
import numpy as np
from bag_tools import read_topics, stamp_ns
from sensor_msgs_py import point_cloud2 as pc2

db, out, voxel = sys.argv[1], sys.argv[2], float(sys.argv[3])
stamps, offsets, pts_all = [], [0], []
for topic, t, m in read_topics(db, {'/front_laser/points'}):
    a = pc2.read_points(m, field_names=['x', 'y', 'z', 'timestamp'], skip_nans=False)
    x, y, z = a['x'], a['y'], a['z']
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    p = np.stack([x[ok], y[ok], z[ok]], axis=1).astype(np.float32)
    st = stamp_ns(m.header)
    tr = (a['timestamp'][ok] - st * 1e-9).astype(np.float32)  # relative to header stamp (<= 0)
    r = np.linalg.norm(p, axis=1)
    keep = (r > 1.2) & (r < 80.0)
    p, tr = p[keep], tr[keep]
    key = np.floor(p / voxel).astype(np.int64)
    key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    _, idx = np.unique(key, return_index=True)
    p, tr = p[idx], tr[idx]
    pts_all.append(np.concatenate([p, tr[:, None]], axis=1))
    stamps.append(st)
    offsets.append(offsets[-1] + len(p))
pts = np.concatenate(pts_all, axis=0)
np.savez(out, stamps=np.array(stamps, dtype=np.int64), offsets=np.array(offsets, dtype=np.int64), pts=pts)
print('scans', len(stamps), 'points', len(pts), 'avg', len(pts) / len(stamps))
