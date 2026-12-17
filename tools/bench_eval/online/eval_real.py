"""Errors of online runs on the real URJC sequences (run_real.sh) against their ground truth (realseq_<r>.npz of
../prepare_real.py: the 2026-11-13 trajectories in the corrected map frame; in/out labels approximate).
    python eval_real.py <tag>[,<tag>...] <full|indoor> [gi1 gi2 gb1 ...]      tags: new, old"""
import glob
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract  # noqa: E402,F401  (adds gnss_sim to the path)
from benchlib import Seq  # noqa: E402
from evaluate import stats  # noqa: E402

RUNS = os.environ.get('OUT', os.path.expanduser('~/inout_data/eval/online/runs'))


def load(run):
    """the arbiter's pose from the run's sqlite3 file (the recorder may not have closed its metadata)."""
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.LATEST)
    db = sqlite3.connect(sorted(glob.glob(os.path.join(run, 'rec', '*.db3')))[0])
    rows = []
    for (d,) in db.execute('SELECT m.data FROM messages m JOIN topics t ON m.topic_id = t.id WHERE t.name = ? '
                           'ORDER BY m.timestamp', (os.environ.get('POSE_TOPIC', '/localizer_node/arbiter/pose'),)):
        m = ts.deserialize_cdr(d, 'geometry_msgs/msg/PoseWithCovarianceStamped')
        p, c = m.pose.pose.position, m.pose.covariance
        rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, np.sqrt(max(c[0] + c[7], 0))))
    return np.array(rows)


tags, mp = sys.argv[1].split(','), sys.argv[2]
names = sys.argv[3:] or ['gi1', 'gi2', 'gb1']
print(f'online, real sequences, map={mp}  (m)')
print(f'{"run":14s} {"mean":>6s} {"rmse":>6s} {"p95":>6s} {"max":>6s} | {"in":>5s} {"out":>5s} {"trans":>5s} | cover')
for tg in tags:
    S = []
    for n in names:
        run = os.path.join(RUNS, f'{tg}_{mp}_real_{n}')
        log = os.path.join(run, 'easynav.log')
        # only finished runs: reading a db3 while it records kills the recorder (database is locked)
        if not glob.glob(os.path.join(run, 'rec', '*.db3')) or 'Interrupt' not in open(log, errors='ignore').read()[-4000:]:
            continue
        r = load(run)
        if len(r) < 50:
            print(f'{tg + " " + n:14s} FAILED (no output)')
            continue
        s = Seq(f'realseq_{n}')
        r = r[(r[:, 0] >= s.gt[0, 0]) & (r[:, 0] <= s.gt[-1, 0])]
        g = s.gt_at(r[:, 0])
        err = np.hypot(r[:, 1] - g[:, 0], r[:, 2] - g[:, 1])
        v = stats(err, s.label_at(r[:, 0]), r[:, 0])
        S.append(v)
        print(f'{tg + " " + n:14s} {v["mean"]:6.2f} {v["rmse"]:6.2f} {v["p95"]:6.2f} {v["max"]:6.2f} | {v["in"]:5.2f} '
              f'{v["out"]:5.2f} {v["tr"]:5.2f} | {(r[-1, 0] - r[0, 0]) / (s.gt[-1, 0] - s.gt[0, 0]):.2f}')
    if S:
        print(f'{tg + " (mean)":14s} {np.mean([v["mean"] for v in S]):6.2f} {np.mean([v["rmse"] for v in S]):6.2f} '
              f'{np.mean([v["p95"] for v in S]):6.2f} {max(v["max"] for v in S):6.2f} | '
              f'{np.nanmean([v["in"] for v in S]):5.2f} {np.nanmean([v["out"] for v in S]):5.2f} {np.nanmean([v["tr"] for v in S]):5.2f} |')
