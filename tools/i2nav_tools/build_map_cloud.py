#!/usr/bin/env python3
"""Accumulates the Mid360 clouds of an i2Nav-Robot sequence at the ground-truth poses into a
cloud with viewpoints (pcl::PointWithViewpoint, binary PCD) in the map frame, for
navmap_from_viewpoints (NavMap + Bonxai).

Each point is deskewed with the ground truth at its own time (Livox offset_time). The cloud is
thinned to one point per voxel and viewpoint cell, so free-space carving keeps rays from
different places while the cloud stays manageable.

usage: build_map_cloud.py --bag <seq>.bag --gt <seq>_gt_map.tum --calib calibration.yaml
                          --out cloud.pcd [--every 2] [--voxel 0.1] [--vp-cell 4.0]
                          [--max-range 40] [--start S] [--duration S]
                          [--gnss-bad <ros2 bag> [--sigma-bad 4.0] [--margin 5.0]]

With --gnss-bad, only the clouds taken while the GNSS of that (converted) bag is bad (no fix or
sigma above --sigma-bad, widened by --margin s) are used: a map of the indoor parts only.
"""

import argparse
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation, Slerp

from i2nav_common import Calibration

LIVOX_POINT = np.dtype([('offset_time', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                        ('reflectivity', 'u1'), ('tag', 'u1'), ('line', 'u1')])


def parse_livox(raw):
    off = 4
    sec, nsec = np.frombuffer(raw, '<u4', 2, off)
    off += 8
    flen = int.from_bytes(raw[off:off + 4], 'little')
    off += 4 + flen
    timebase = int.from_bytes(raw[off:off + 8], 'little')
    off += 8 + 4 + 1 + 3
    n = int.from_bytes(raw[off:off + 4], 'little')
    off += 4
    pts = np.frombuffer(raw, dtype=LIVOX_POINT, count=n, offset=off)
    return int(sec) * 1_000_000_000 + int(nsec), timebase, pts


def gnss_bad_times(bag, sigma_bad):
    """Times (s) of the bag's /gps/fix that are bad, and the seconds of the gaps without fixes."""
    import glob
    import sqlite3
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_LYRICAL)
    con = sqlite3.connect(sorted(glob.glob(str(bag) + '/*.db3'))[0])
    tid, typ = con.execute("SELECT id, type FROM topics WHERE name = '/gps/fix'").fetchone()
    t, bad = [], []
    for (data,) in con.execute('SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp',
                               (tid,)):
        m = ts.deserialize_cdr(data, typ)
        t.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        bad.append(m.status.status < 0 or m.position_covariance[0] > sigma_bad ** 2)
    t, bad = np.array(t), np.array(bad)
    gaps = [np.arange(a + 1.0, b, 1.0) for a, b in zip(t[:-1], t[1:]) if b - a > 2.0]
    return np.sort(np.concatenate([t[bad]] + gaps)) if len(t) else np.array([])


def thin(keys, pts, vps):
    _, idx = np.unique(keys, return_index=True)
    return keys[idx], pts[idx], vps[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, type=Path)
    ap.add_argument('--gt', required=True, type=Path)
    ap.add_argument('--calib', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--every', type=int, default=2, help='use one cloud of every N')
    ap.add_argument('--voxel', type=float, default=0.1)
    ap.add_argument('--vp-cell', type=float, default=4.0)
    ap.add_argument('--max-range', type=float, default=40.0)
    ap.add_argument('--min-range', type=float, default=1.0, help='drops the robot itself')
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--duration', type=float, default=0.0)
    ap.add_argument('--gnss-bad', type=Path, help='converted bag whose /gps/fix selects clouds')
    ap.add_argument('--sigma-bad', type=float, default=4.0)
    ap.add_argument('--margin', type=float, default=5.0)
    args = ap.parse_args()

    bad_t = None
    if args.gnss_bad:
        bad_t = gnss_bad_times(args.gnss_bad, args.sigma_bad)
        print(f'{len(bad_t)} fixes with bad GNSS (or gaps) select the clouds')

    calib = Calibration(args.calib)
    T_bf_l = calib.T_bf_lidar['mid360']
    gt = np.loadtxt(args.gt)
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]  # strictly increasing times
    gt_t = gt[:, 0]
    slerp = Slerp(gt_t, Rotation.from_quat(gt[:, 4:8]))

    def poses_at(t):
        """map -> base_footprint at times t: rotations and translations."""
        t = np.clip(t, gt_t[0], gt_t[-1])
        p = np.stack([np.interp(t, gt_t, gt[:, k]) for k in (1, 2, 3)], axis=1)
        return slerp(t), p

    v, vc = args.voxel, args.vp_cell
    acc_k, acc_p, acc_v = [], [], []
    keys_all = pts_all = vps_all = None
    used = 0

    def flush():
        nonlocal keys_all, pts_all, vps_all, acc_k, acc_p, acc_v
        if not acc_k:
            return
        k, p, w = thin(np.concatenate(acc_k), np.concatenate(acc_p), np.concatenate(acc_v))
        if keys_all is not None:
            k, p, w = thin(np.concatenate([keys_all, k]), np.concatenate([pts_all, p]),
                           np.concatenate([vps_all, w]))
        keys_all, pts_all, vps_all = k, p, w
        acc_k, acc_p, acc_v = [], [], []

    with AnyReader([args.bag]) as reader:
        conns = [c for c in reader.connections if c.topic == '/livox/mid360/points']
        t0 = reader.start_time + int(args.start * 1e9)
        t1 = reader.end_time if args.duration <= 0 else t0 + int(args.duration * 1e9)
        for i, (c, ts, data) in enumerate(reader.messages(connections=conns, start=t0, stop=t1)):
            if i % args.every:
                continue
            stamp, timebase, pts = parse_livox(bytes(data))
            if stamp * 1e-9 < gt_t[0] or stamp * 1e-9 > gt_t[-1]:
                continue
            if bad_t is not None and (len(bad_t) == 0 or
                                      np.min(np.abs(bad_t - stamp * 1e-9)) > args.margin):
                continue
            xyz = np.stack([pts['x'], pts['y'], pts['z']], axis=1).astype(np.float64)
            r = np.linalg.norm(xyz, axis=1)
            ok = (r > args.min_range) & (r < args.max_range)
            xyz = xyz[ok]
            # Point times: timebase (ns) + offset_time (ns); the header stamp if timebase is off
            base = timebase if abs(timebase - stamp) < 1e9 else stamp
            tp = (base + pts['offset_time'][ok].astype(np.int64)) * 1e-9
            pb = (T_bf_l[:3, :3] @ xyz.T).T + T_bf_l[:3, 3]
            R, p = poses_at(tp)
            pw = R.apply(pb) + p
            Rv, pv = poses_at(np.array([stamp * 1e-9]))
            vp = Rv.apply(T_bf_l[:3, 3])[0] + pv[0]
            vk = np.floor(vp[:2] / vc).astype(np.int64)
            ik = np.floor(pw / v).astype(np.int64)
            # voxel (21 bits per axis) and viewpoint cell (10 bits per axis) in one key
            key = ((ik[:, 0] & 0x1FFFFF) << 43) | ((ik[:, 1] & 0x1FFFFF) << 22) | \
                ((ik[:, 2] & 0x3FFF) << 8) | (((vk[0] & 0xF) << 4) | (vk[1] & 0xF))
            acc_k.append(key)
            acc_p.append(pw.astype(np.float32))
            acc_v.append(np.tile(vp.astype(np.float32), (len(pw), 1)))
            used += 1
            if used % 200 == 0:
                flush()
                print(f'  {used} clouds, {len(keys_all)} points')
        flush()

    n = len(pts_all)
    print(f'{used} clouds -> {n} points with viewpoints')
    rec = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('vp_x', '<f4'),
                             ('vp_y', '<f4'), ('vp_z', '<f4')])
    rec['x'], rec['y'], rec['z'] = pts_all.T
    rec['vp_x'], rec['vp_y'], rec['vp_z'] = vps_all.T
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
           'FIELDS x y z vp_x vp_y vp_z\nSIZE 4 4 4 4 4 4\nTYPE F F F F F F\n'
           'COUNT 1 1 1 1 1 1\n'
           f'WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n')
    with open(args.out, 'wb') as f:
        f.write(hdr.encode())
        f.write(rec.tobytes())
    print(f'written {args.out}')


if __name__ == '__main__':
    main()
