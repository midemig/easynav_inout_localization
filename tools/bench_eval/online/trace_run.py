"""trace_run.py <run dir> <seq> [topic]: the estimate against the ground truth along a finished run."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract  # noqa: E402,F401
from benchlib import Seq  # noqa: E402

os.environ['POSE_TOPIC'] = sys.argv[3] if len(sys.argv) > 3 else '/localizer_node/arbiter/pose'
ns = {'__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_online.py')}
exec(open(ns['__file__']).read().split('tags, mp = ')[0], ns)
r = ns['load'](sys.argv[1])
s = Seq(sys.argv[2])
g = s.gt_at(r[:, 0])
e = np.hypot(r[:, 1] - g[:, 0], r[:, 2] - g[:, 1])
lab = s.label_at(r[:, 0])
for k in range(0, len(r), max(len(r) // int(os.environ.get('ROWS', 16)), 1)):
    print(f't {r[k, 0] - r[0, 0]:5.0f} {"in " if lab[k] == 0 else "out"} err {e[k]:6.2f} est ({r[k, 1]:7.2f},{r[k, 2]:7.2f}) '
          f'gt ({g[k, 0]:7.2f},{g[k, 1]:7.2f}) sigma {r[k, 3]:.2f}')
