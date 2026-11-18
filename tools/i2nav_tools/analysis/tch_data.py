#!/usr/bin/env python3
"""Replay data for the Three-Cornered-Hat localizer: the inputs a localizer sees (wheel odometry,
heading source, AMCL estimates with their covariance, GNSS fixes with their reported deviation)
and the ground truth, on one clock, from the prepared datasets and the recorded runs.

AMCL comes from a HybridLocalizer run recorded without re-seeding (topic
/localizer_node/hybrid/map_pose): its estimates do not depend on the GNSS, so a simulation run can
be paired with every emulated receiver.

  <name>.npz        odom (t, x, y, yaw), head (t, yaw), amcl (t, x, y, yaw, cov 3x3 row-major),
                    gnss (t, x, y, sx, sy) only fixes with a solution, gt (t, x, y, yaw),
                    covered (t, 0/1 antenna under a roof), hybrid (t, x, y, yaw: the run's
                    HybridLocalizer output), lever (2)
  <name>_events.csv the same inputs, one per line in time order, for tch_replay (C++):
                    O,t,x,y,yaw | H,t,yaw | A,t,x,y,yaw,c00..c22 | G,t,x,y,sx,sy

usage: tch_data.py <out dir> <name>=<run>:<dataset key> [...]
  e.g. p00_indoor=health_p00_indoor:urjc_prueba_00
       corridor_gq7=sim_health_corridor_f9p:sim_corridor_s1_gq7
       p01_full=-:urjc_prueba_01   (run "-": no recorded AMCL, for online runs only: tch_online.py
                                    puts each run's own)
"""

import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnss_transitions as G  # noqa: E402

HLW = G.HLW
GTD = {'urjc': HLW / 'analysis/gnss_transitions', 'i2nav': HLW / 'analysis/gnss_transitions',
       'sim': HLW / 'sim/analysis'}


def read_topic(run, topic, typ):
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.LATEST)
    db = sqlite3.connect(str(sorted((HLW / 'runs' / run / 'rec').glob('*.db3'))[0]))
    rows = db.execute("SELECT m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
                      "WHERE t.name = ? ORDER BY m.timestamp", (topic,)).fetchall()
    return [ts.deserialize_cdr(d, typ) for _, d in rows]


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def amcl_of(run):
    out = []
    for m in read_topic(run, '/localizer_node/hybrid/map_pose',
                        'geometry_msgs/msg/PoseWithCovarianceStamped'):
        c = np.array(m.pose.covariance).reshape(6, 6)[np.ix_([0, 1, 5], [0, 1, 5])]
        out.append([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.pose.pose.position.x,
                    m.pose.pose.position.y, yaw_q(m.pose.pose.orientation), *c.ravel()])
    a = np.array(out)
    a = a[np.argsort(a[:, 0], kind='stable')]
    return a[np.r_[True, np.diff(a[:, 0]) > 0]]


def heading_urjc(seq):
    """URJC: the robot's odometry yaw is useless (skid steer) and the IMU's jumps indoors: the
    gyro integrated, its bias taken while the robot stands still at the start (as
    sensor_conditioner does online)."""
    imu = np.load(HLW / f'analysis/{G.URJC_SHORT[seq]}_basic.npz')['imu']
    t, wz = imu[:, 0] * 1e-9, imu[:, 5]
    still = t < t[0] + 5.0
    wz = wz - np.median(wz[still])
    yaw = np.r_[0.0, np.cumsum(0.5 * (wz[1:] + wz[:-1]) * np.diff(t))]
    return np.stack([t, yaw], 1)


def build(run, key):
    ds, seq = key.split('_', 1)
    S = dict(i2nav=G.load_i2nav, urjc=G.load_urjc, sim=G.load_sim)[ds](seq)
    gt_yaw = S['gt_R'].as_euler('zyx')[:, 0]
    gt = np.stack([S['gt_t'], S['gt_xyz'][:, 0], S['gt_xyz'][:, 1], gt_yaw], 1)
    odom = S['odom'][np.r_[True, np.diff(S['odom'][:, 0]) > 0]]
    head = heading_urjc(seq) if ds == 'urjc' else odom[:, [0, 3]].copy()
    v = np.isfinite(S['fix_xy'][:, 0])
    gnss = np.concatenate([S['fix_t'][v, None], S['fix_xy'][v], S['sig'][v]], 1)
    amcl = amcl_of(run) if run != '-' else np.zeros((0, 13))
    # HybridLocalizer's own output in that run (for comparison)
    hyb = np.array([[m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.pose.pose.position.x,
                     m.pose.pose.position.y, yaw_q(m.pose.pose.orientation)]
                    for m in (read_topic(run, '/localizer_node/hybrid/pose',
                                         'geometry_msgs/msg/PoseWithCovarianceStamped')
                              if run != '-' else [])]).reshape(-1, 4)
    # The antenna under a roof (from the map, gnss_transitions' label along the ground truth)
    A = np.load(GTD[ds] / f'{key}.npz', allow_pickle=True)
    covered = np.stack([A['tg'] + S['gt_t'][0], A['covered_g'].astype(float)], 1)
    ends = [gt, odom] + ([amcl] if len(amcl) else [])
    t0, t1 = max(a[0, 0] for a in ends), min(a[-1, 0] for a in ends)
    cut = lambda a: a[(a[:, 0] >= t0) & (a[:, 0] <= t1)]  # noqa: E731
    return dict(odom=cut(odom), head=cut(head), amcl=cut(amcl), gnss=cut(gnss), gt=cut(gt),
                covered=cut(covered), hybrid=cut(hyb), lever=np.asarray(S['lever'][:2], float))


def write_events(D, path):
    ev = [(r[0], 'O', r[1:4]) for r in D['odom']]
    ev += [(r[0], 'H', r[1:2]) for r in D['head']]
    ev += [(r[0], 'A', r[1:]) for r in D['amcl']]
    ev += [(r[0], 'G', r[1:5]) for r in D['gnss']]
    ev.sort(key=lambda e: e[0])
    with open(path, 'w') as f:
        f.write(f'# lever {D["lever"][0]:.4f} {D["lever"][1]:.4f}\n')
        for t, k, vals in ev:
            f.write(f'{k},{t:.6f},' + ','.join(f'{x:.6g}' for x in vals) + '\n')


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[2:]:
        name, spec = arg.split('=')
        run, key = spec.split(':')
        D = build(run, key)
        np.savez(out / f'{name}.npz', **D)
        write_events(D, out / f'{name}_events.csv')
        print(f'{name}: {len(D["odom"])} odom, {len(D["amcl"])} amcl, {len(D["gnss"])} fixes, '
              f'{D["gt"][-1, 0] - D["gt"][0, 0]:.0f} s')


if __name__ == '__main__':
    main()
