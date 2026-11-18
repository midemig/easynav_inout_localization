#!/usr/bin/env python3
"""Online runs (run_experiment.sh) of TchLocalizer or HybridLocalizer, in tch_eval.py's format.

TchLocalizer: /localizer_node/tch/pose (output, covariance) and /status
  [0 t, 1 amcl status, 2 gnss status, 3 fused amcl, 4 fused gnss, 5 q_amcl, 6 q_gnss, 7 q_cross,
   8 q_slide, 9 nis_amcl, 10 nis_gnss, 11-12 bias, 13 odometry scale, 14 position sigma,
   15 yaw sigma, 16-17 AMCL increment var, 18-19 GNSS increment var, 20 odometry hat ratio,
   21 seed score, 22 time without source, 23 z, 24 epoch t, 25-27 filter x, y, yaw]
HybridLocalizer: /localizer_node/hybrid/pose and /status (map_ok = 3, gnss_ok = 4).
SourceArbiter (runs arb*: /localizer_node/arbiter; arbF*: as FusionLocalizer's global stage,
/localizer_node/fusion/global_filter): /pose, /status (6 odometry scale; per source, 18 fields
from 16: status first) and /sources/<name> (the hosted AMCL: sources/amcl). Sources amcl, gnss.
The AMCL hosted in the run (map_pose) replaces the replay data's, so that tch_eval's 'amcl'
column is that run's AMCL (re-seeded or not).

usage: tch_online.py <data dir> <out dir> <run>:<data name> [...]
  writes <out dir>/<run>_pose.csv and <out dir>/<run>.npz (the data with the run's AMCL)
"""

import math
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

HLW = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws'))


def read_topic(run, topic, typ):
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.LATEST)
    dbs = sorted((HLW / 'runs' / run / 'rec').glob('*.db3'))
    if not dbs:
        return []
    db = sqlite3.connect(str(dbs[0]))
    rows = db.execute("SELECT m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id = t.id "
                      "WHERE t.name = ? ORDER BY m.timestamp", (topic,)).fetchall()
    return [ts.deserialize_cdr(d, typ) for _, d in rows]


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def poses(run, topic):
    out = []
    for m in read_topic(run, topic, 'geometry_msgs/msg/PoseWithCovarianceStamped'):
        c = np.array(m.pose.covariance).reshape(6, 6)
        out.append([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.pose.pose.position.x,
                    m.pose.pose.position.y, yaw_q(m.pose.pose.orientation), c[0, 0], c[0, 1], c[1, 1],
                    c[5, 5], *c[np.ix_([0, 1, 5], [0, 1, 5])].ravel()])
    a = np.array(out).reshape(-1, 17)
    a = a[np.argsort(a[:, 0], kind='stable')]
    return a[np.r_[True, np.diff(a[:, 0]) > 0]] if len(a) else a


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[3:]:
        run, name = arg.split(':')
        method = 'tch' if 'tch' in run else ('arbiter' if run.startswith('arb') else 'hybrid')
        base = f'/localizer_node/{method}'
        if run.startswith('arbF'):
            base = '/localizer_node/fusion/global_filter'
        P = poses(run, f'{base}/pose')
        st = np.array([m.data for m in read_topic(run, f'{base}/status',
                                                   'std_msgs/msg/Float64MultiArray')])
        if not len(P) or not len(st):
            print(f'{run}: nothing recorded')
            continue
        # statuses at the poses: tch 0 = in use; hybrid map_ok / gnss_ok -> 0 when in use
        k = np.clip(np.searchsorted(st[:, 0], P[:, 0]), 0, len(st) - 1)
        if method == 'tch':
            amcl_st, gnss_st = st[k, 1], st[k, 2]
            scale = st[k, 13]
        elif method == 'arbiter':
            amcl_st, gnss_st = st[k, 16], st[k, 34]
            scale = st[k, 6]
        else:
            amcl_st, gnss_st = 1.0 - st[k, 3], 1.0 - st[k, 4]
            scale = np.zeros(len(P))
        cols = np.column_stack([P[:, :8], np.zeros((len(P), 4)), amcl_st, gnss_st, scale])
        np.savetxt(out / f'{run}_pose.csv', cols, delimiter=',', fmt='%.6f',
                   header='t,x,y,yaw,pxx,pxy,pyy,pyaw,bx,by,pbx,pby,amcl_status,gnss_status,scale',
                   comments='')
        if method in ('tch', 'arbiter'):
            np.save(out / f'{run}_status.npy', st)
        # The data with this run's AMCL
        D = dict(np.load(data / f'{name}.npz'))
        mp = poses(run, f'{base}/sources/amcl' if method == 'arbiter' else f'{base}/map_pose')
        if len(mp):
            D['amcl'] = np.column_stack([mp[:, :4], mp[:, 8:]])
        D['hybrid'] = np.zeros((0, 4))
        np.savez(out / f'{run}.npz', **D)
        print(f'{run}: {len(P)} poses, {len(st)} status, {len(mp)} AMCL')


if __name__ == '__main__':
    main()
