"""Per-sequence table of the online runs on the simulated bench (finished runs only).
    python summary_online.py <map> <label>=<tag>[+<tag>...][@<pose topic>] ...
Several tags of one label are repetitions: their mean, and the spread between them, are shown."""
import glob
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract  # noqa: E402,F401
from benchlib import Seq, sequences  # noqa: E402
from evaluate import stats  # noqa: E402

RUNS = os.environ.get('OUT', os.path.expanduser('~/inout_data/eval/online/runs'))
BENCH = os.path.expanduser('~/inout_data/bench')
ns = {'__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_online.py')}
src = open(ns['__file__']).read().split('tags, mp = ')[0]


def run_stats(tag, mp, name, topic, seq):
    run = os.path.join(RUNS, f'{tag}_{mp}_{name}')
    log = os.path.join(run, 'easynav.log')
    if not glob.glob(os.path.join(run, 'rec', '*.db3')) or 'Interrupt' not in open(log, errors='ignore').read()[-4000:]:
        return None
    os.environ['POSE_TOPIC'] = topic
    env = dict(ns)
    exec(src, env)
    r = env['load'](run)
    if len(r) < 50:
        return dict(mean=np.nan, max=np.nan, out=np.nan, tr=np.nan)
    r = r[(r[:, 0] >= seq.gt[0, 0]) & (r[:, 0] <= seq.gt[-1, 0])]
    g = seq.gt_at(r[:, 0])
    err = np.hypot(r[:, 1] - g[:, 0], r[:, 2] - g[:, 1])
    s = stats(err, seq.label_at(r[:, 0]), r[:, 0])
    s['in_'] = s['in']
    return s


def main():
    mp = sys.argv[1]
    cols = []
    for a in sys.argv[2:]:
        label, rest = a.split('=')
        tags, _, topic = rest.partition('@')
        cols.append((label, tags.split('+'), topic or '/localizer_node/arbiter/pose'))
    names = sequences()
    T = {c[0]: {} for c in cols}
    for n in names:
        seq = Seq(n)
        for label, tags, topic in cols:
            T[label][n] = [s for s in (run_stats(t, mp, n, topic, seq) for t in tags) if s]
    print(f'| secuencia | categoría | ' + ' | '.join(c[0] for c in cols) + ' |')
    print('|---|---|' + '---|' * len(cols))
    for n in names:
        cat = yaml.safe_load(open(os.path.join(BENCH, n, 'meta.yaml')))['category']
        row = []
        for label, _, _ in cols:
            v = [s['mean'] for s in T[label][n]]
            row.append(f'{np.mean(v):.2f}' + (f' ±{np.std(v):.2f}' if len(v) > 1 else '') if v else '–')
        print(f'| {n} | {cat} | ' + ' | '.join(row) + ' |')
    for key, title in (('mean', '**media**'), ('in_', 'interior'), ('out', 'exterior'), ('tr', 'transición'), ('max', 'máximo')):
        row = []
        for label, _, _ in cols:
            per = [np.nanmean([s[key] for s in v]) if key != 'max' else np.nanmax([s[key] for s in v])
                   for v in T[label].values() if v]
            if not per:
                row.append('–')
            elif key == 'max':
                row.append(f'{np.nanmax(per):.2f}')
            else:
                row.append(f'{np.nanmean(per):.2f} ({len(per)})' if key == 'mean' else f'{np.nanmean(per):.2f}')
        print(f'| {title} | | ' + ' | '.join(row) + ' |')
    # spread between repetitions
    for label, tags, _ in cols:
        if len(tags) > 1:
            sd = [np.std([s['mean'] for s in v]) for v in T[label].values() if len(v) > 1]
            if sd:
                print(f'{label}: dispersión entre repeticiones de la media por secuencia: mediana {np.median(sd):.2f} m, máx. {np.max(sd):.2f} m ({len(sd)} secuencias)')


if __name__ == '__main__':
    main()
