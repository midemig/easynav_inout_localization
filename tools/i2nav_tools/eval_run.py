#!/usr/bin/env python3
"""Error of a localizer run against a reference trajectory.

Reads the run's recorded pose (default /localizer_node/hybrid/pose) and, if present, the hybrid's
status, from the run's rec/*.db3 (no metadata.yaml needed), and compares it at the reference times
with the reference: a TUM file (t x y z qx qy qz qw, e.g. <seq>_gt_map.tum) or an .npz with
'stamps' (ns) and 'poses' (4x4).

usage: eval_run.py <run_dir> --ref <ref.tum|ref.npz> [--topic T|tf] [--csv out.csv]
"""

import argparse
import glob
import sqlite3

import numpy as np
from rosbags.typesys import Stores, get_typestore

TS = get_typestore(Stores.ROS2_LYRICAL)
MODES = {0: 'none', 1: 'map', 2: 'gnss', 3: 'both', 4: 'dead reckoning', 5: 'degraded map',
         6: 'degraded gnss'}


def read(db, topic):
    con = sqlite3.connect(db)
    row = con.execute('SELECT id, type FROM topics WHERE name = ?', (topic,)).fetchone()
    if row is None:
        return []
    tid, typ = row
    out = [(ts, TS.deserialize_cdr(data, typ)) for ts, data in con.execute(
        'SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp', (tid,))]
    con.close()
    return out


def yaw_of_q(qx, qy, qz, qw):
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_ref(path):
    if path.endswith('.npz'):
        d = np.load(path)
        P = d['poses']
        return d['stamps'] * 1e-9, P[:, 0, 3], P[:, 1, 3], np.arctan2(P[:, 1, 0], P[:, 0, 0])
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1], a[:, 2], yaw_of_q(a[:, 4], a[:, 5], a[:, 6], a[:, 7])


def from_tf(db):
    """Robot pose from the recorded /tf: the latest map -> odom composed with odom ->
    base_footprint at each odometry stamp."""
    mo, od = [], []
    for _, m in read(db, '/tf'):
        for tr in m.transforms:
            s = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
            q, p = tr.transform.rotation, tr.transform.translation
            row = (s, p.x, p.y, yaw_of_q(q.x, q.y, q.z, q.w))
            if tr.header.frame_id == 'map' and tr.child_frame_id == 'odom':
                mo.append(row)
            elif tr.header.frame_id == 'odom':
                od.append(row)
    mo, od = np.array(sorted(mo)), np.array(sorted(od))
    od = od[od[:, 0] >= mo[0, 0]]
    i = np.searchsorted(mo[:, 0], od[:, 0], side='right') - 1
    c, s = np.cos(mo[i, 3]), np.sin(mo[i, 3])
    x = mo[i, 1] + c * od[:, 1] - s * od[:, 2]
    y = mo[i, 2] + s * od[:, 1] + c * od[:, 2]
    return od[:, 0], x, y, np.unwrap(mo[i, 3] + od[:, 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--topic', default='/localizer_node/hybrid/pose',
                    help="pose topic, or 'tf' for map -> odom composed with the odometry")
    ap.add_argument('--csv')
    args = ap.parse_args()

    db = sorted(glob.glob(args.run + '/rec/*.db3'))[0]
    if args.topic == 'tf':
        t, x, y, yaw = from_tf(db)
    else:
        poses = read(db, args.topic)
        if not poses:
            print(f'{args.run}: no {args.topic}')
            return
        t = np.array([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for _, m in poses])
        x = np.array([m.pose.pose.position.x for _, m in poses])
        y = np.array([m.pose.pose.position.y for _, m in poses])
        q = [m.pose.pose.orientation for _, m in poses]
        yaw = np.unwrap(np.array([yaw_of_q(o.x, o.y, o.z, o.w) for o in q]))

    rt, rx, ry, ryaw = load_ref(args.ref)
    ok = (rt >= t[0]) & (rt <= t[-1])
    rt, rx, ry, ryaw = rt[ok], rx[ok], ry[ok], ryaw[ok]
    # Only where the run published recently (no interpolation across gaps)
    idx = np.clip(np.searchsorted(t, rt), 1, len(t) - 1)
    gap = np.minimum(np.abs(t[idx] - rt), np.abs(t[idx - 1] - rt))
    fresh = gap < 1.0
    ex = np.interp(rt, t, x) - rx
    ey = np.interp(rt, t, y) - ry
    eyaw = wrap(np.interp(rt, t, yaw) - ryaw)
    err = np.hypot(ex, ey)[fresh]
    eyaw = np.degrees(np.abs(eyaw[fresh]))
    print(f'{args.run.rstrip("/").split("/")[-1]}: {fresh.sum()} poses over '
          f'{rt[-1] - rt[0]:.0f} s | error mean {err.mean():.2f} m, median {np.median(err):.2f}, '
          f'p95 {np.percentile(err, 95):.2f}, max {err.max():.2f} | yaw mean {eyaw.mean():.1f} '
          f'deg, p95 {np.percentile(eyaw, 95):.1f}')

    status = read(db, args.topic.rsplit('/', 1)[0] + '/status')
    if status:
        s = np.array([m.data for _, m in status])
        modes, counts = np.unique(s[:, 1].astype(int), return_counts=True)
        print('  modes: ' + ', '.join(f'{MODES.get(m, m)} {100 * c / len(s):.0f}%'
                                      for m, c in zip(modes, counts)))
        print(f'  map ok {100 * s[:, 3].mean():.0f}%, gnss ok {100 * s[:, 4].mean():.0f}%')
    if args.csv:
        np.savetxt(args.csv, np.column_stack([rt[fresh], np.hypot(ex, ey)[fresh], eyaw]),
                   header='t err_xy_m err_yaw_deg', fmt='%.3f')


if __name__ == '__main__':
    main()
