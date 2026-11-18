#!/usr/bin/env python3
"""Evaluation data (tch_data.py's format) for the simulated twins of the URJC bags: the real bag's
data (<route>_full.npz: ground truth, cover, GNSS) moved to the simulation's clock (the trajectory's
start = the twin's first ground truth + trajectory_player's start_delay), with the twin's own
wheel odometry (/odom), so that tch_online.py and arb_transitions.py evaluate runs on the twin.

usage: sim_twin_data.py <data dir> <route> [...]   (bags $H/sim/bags/urjc_<route>_s1; writes
       <data dir>/s<route>_full.npz)
"""
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
from rosbags.typesys import Stores, get_typestore

H = Path(os.environ.get('INOUT_DATA', '/naspool/bagfiles/in_out/hybrid_loc_ws'))
DELAY = 2.0                     # trajectory_player's start_delay
ts = get_typestore(Stores.LATEST)


def topic(db, name, typ):
    return [ts.deserialize_cdr(d, typ) for (d,) in db.execute(
        'SELECT m.data FROM messages m JOIN topics t ON m.topic_id = t.id WHERE t.name = ? ORDER BY m.timestamp', (name,))]


def stamp(m):
    return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec


def main():
    out = Path(sys.argv[1])
    for r in sys.argv[2:]:
        D = dict(np.load(out / f'{r}_full.npz'))
        ref0 = np.load(H / f'analysis/{r}_ref_map.npz')['stamps'][0] * 1e-9
        db = sqlite3.connect(str(sorted((H / f'sim/bags/urjc_{r}_s1').glob('*.db3'))[0]))
        t_sim0 = stamp(topic(db, '/ground_truth/odom', 'nav_msgs/msg/Odometry')[0]) + DELAY
        shift = t_sim0 - ref0
        for k in ('head', 'amcl', 'gnss', 'gt', 'covered', 'hybrid'):
            if len(D[k]):
                D[k] = D[k].copy()
                D[k][:, 0] += shift
        od = topic(db, '/odom', 'nav_msgs/msg/Odometry')
        D['odom'] = np.array([[stamp(m), m.pose.pose.position.x, m.pose.pose.position.y,
                               2 * np.arctan2(m.pose.pose.orientation.z, m.pose.pose.orientation.w)] for m in od])
        D['head'] = D['odom'][:, [0, 3]].copy()
        np.savez(out / f's{r}_full.npz', **D)
        print(f's{r}_full: shift {shift:.1f} s, {len(od)} odometry messages')


if __name__ == '__main__':
    main()
