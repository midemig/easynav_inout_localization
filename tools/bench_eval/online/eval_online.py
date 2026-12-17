"""Errors of online runs (run_online.sh) against the bench ground truth.
    python eval_online.py <tag>[,<tag>...] <full|indoor> [seq ...]      tags: new, old (or new_<suffix>)"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract  # noqa: E402,F401  (adds gnss_sim to the path)
from benchlib import Seq, sequences  # noqa: E402
from evaluate import stats  # noqa: E402

RUNS = os.environ.get('OUT', os.path.expanduser('~/inout_data/eval/online/runs'))


def load(run):
    """the arbiter's pose from the run's sqlite3 file (the recorder may not have closed its metadata)."""
    import sqlite3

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
names = sys.argv[3:] or sequences()
print(f'online, map={mp}  (mean over sequences of per-sequence stats, m)')
print(f'{"config":10s} {"n":>3s} {"mean":>6s} {"rmse":>6s} {"p95":>6s} {"max":>6s} | {"in":>5s} {"out":>5s} {"trans":>5s} | worst seq')
for tg in tags:
    S = {}
    for n in names:
        run = os.path.join(RUNS, f'{tg}_{mp}_{n}')
        log = os.path.join(run, 'easynav.log')
        # only finished runs: reading a db3 while it records kills the recorder (database is locked)
        if not glob.glob(os.path.join(run, 'rec', '*.db3')) or 'Interrupt' not in open(log, errors='ignore').read()[-4000:]:
            continue
        r = load(run)
        if len(r) < 50:
            S[n] = None
            continue
        s = Seq(n)
        r = r[(r[:, 0] >= s.gt[0, 0]) & (r[:, 0] <= s.gt[-1, 0])]
        g = s.gt_at(r[:, 0])
        err = np.hypot(r[:, 1] - g[:, 0], r[:, 2] - g[:, 1])
        S[n] = stats(err, s.label_at(r[:, 0]), r[:, 0])
        S[n]['cover'] = (r[-1, 0] - r[0, 0]) / (s.gt[-1, 0] - s.gt[0, 0])
    ok = {n: v for n, v in S.items() if v}
    if not ok:
        print(tg, 'no runs')
        continue
    ks = ('mean', 'rmse', 'p95', 'in', 'out', 'tr')
    a = {k: np.nanmean([v[k] for v in ok.values()]) for k in ks}
    worst = max(ok, key=lambda n: ok[n]['mean'])
    print(f'{tg:10s} {len(ok):3d} {a["mean"]:6.2f} {a["rmse"]:6.2f} {a["p95"]:6.2f} {max(v["max"] for v in ok.values()):6.2f} | '
          f'{a["in"]:5.2f} {a["out"]:5.2f} {a["tr"]:5.2f} | {worst} {ok[worst]["mean"]:.2f}')
    if os.environ.get('PER_SEQ'):
        for n in sorted(S):
            v = S[n]
            print(f'    {n} ' + ('FAILED (no output)' if not v else
                  f'mean {v["mean"]:5.2f} max {v["max"]:6.2f} in {v["in"]:5.2f} out {v["out"]:5.2f} tr {v["tr"]:5.2f} cover {v["cover"]:.2f}'))
