#!/usr/bin/env python3
"""Light LiDAR odometry (easynav_hybrid_localizer/scripts/lidar_odometry.py) on a recorded
sequence, added to the replay data of tch_data.py as 'lidar' (t, x, y, yaw, inlier ratio) and to
the events file as L,t,x,y,yaw lines.

usage: tch_lidar.py <data dir> <sequence> <data name> [...]
  sequence: i2nav:<seq> | sim:<world>_<run> | urjc:<p00|p03>
"""

import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'easynav_hybrid_localizer/scripts'))
from lidar_odometry import LightLidarOdometry, cloud_xyz  # noqa: E402

HLW = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws'))


def bag_clouds(db3):
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.LATEST)
    db = sqlite3.connect(str(db3))
    T = np.eye(4)
    row = db.execute("SELECT m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
                     "WHERE t.name = '/tf_static'").fetchall()
    frames = {}
    for (raw,) in row:
        for tr in ts.deserialize_cdr(raw, 'tf2_msgs/msg/TFMessage').transforms:
            frames[tr.child_frame_id] = tr
    first = True
    for (raw,) in db.execute("SELECT m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
                             "WHERE t.name = '/points' ORDER BY m.timestamp"):
        m = ts.deserialize_cdr(raw, 'sensor_msgs/msg/PointCloud2')
        if first:
            tr = frames[m.header.frame_id]
            q, v = tr.transform.rotation, tr.transform.translation
            T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [v.x, v.y, v.z]
            first = False
        yield m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, cloud_xyz(m), T


def urjc_clouds(short):
    s = np.load(HLW / f'analysis/{short}_scans.npz')
    stamps, offsets, pts = s['stamps'], s['offsets'], s['pts']     # read once (npz is lazy)
    T = np.eye(4)
    T[:3, 3] = [-0.118, 0.0, 0.449]
    for k in range(len(stamps)):
        yield stamps[k] * 1e-9, pts[offsets[k]:offsets[k + 1], :3].astype(float), T


def run(seq):
    kind, name = seq.split(':')
    if kind == 'i2nav':
        gen = bag_clouds(next((HLW / f'i2nav/ros2/{name}').glob('*.db3')))
    elif kind == 'sim':
        gen = bag_clouds(next((HLW / f'sim/bags/{name}').glob('*.db3')))
    else:
        gen = urjc_clouds(name)
    lo, out, tic = None, [], time.time()
    for k, (t, pts, T) in enumerate(gen):
        if lo is None:
            lo = LightLidarOdometry(T, threads=6)
        P, ratio, _ = lo.process(t, pts)
        out.append([t, P[0, 3], P[1, 3], np.arctan2(P[1, 0], P[0, 0]), ratio])
        if k % 2000 == 0:
            print(f'{seq} {k} scans {time.time() - tic:.0f} s', flush=True)
    return np.array(out)


def main():
    data = Path(sys.argv[1])
    L = run(sys.argv[2])
    np.save(data / f'lidar_{sys.argv[2].replace(":", "_")}.npy', L)
    for name in sys.argv[3:]:
        D = dict(np.load(data / f'{name}.npz'))
        t0, t1 = D['odom'][0, 0], D['odom'][-1, 0]
        D['lidar'] = L[(L[:, 0] >= t0) & (L[:, 0] <= t1)]
        np.savez(data / f'{name}.npz', **D)
        ev = [l for l in open(data / f'{name}_events.csv') if not l.startswith('L,')]
        head, body = ev[0], ev[1:]
        lines = [(float(l.split(',')[1]), l) for l in body]
        lines += [(r[0], f'L,{r[0]:.6f},{r[1]:.6g},{r[2]:.6g},{r[3]:.6g}\n') for r in D['lidar']]
        lines.sort(key=lambda x: x[0])
        with open(data / f'{name}_events.csv', 'w') as f:
            f.write(head)
            f.writelines(l for _, l in lines)
        print(f'{name}: {len(D["lidar"])} LiDAR poses')


if __name__ == '__main__':
    main()
