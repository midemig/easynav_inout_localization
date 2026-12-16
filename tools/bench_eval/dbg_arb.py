import sys, os, subprocess
import numpy as np
from benchlib import *
from core import *
from methods import events, start
name, mp = sys.argv[1], sys.argv[2]
seq = Seq(name); m = GridMap.load(os.path.join(DATA, f'map_{mp}.npz'))
rng = np.random.default_rng(0); dr = DeadReckoning(seq, 0.0); ev = events(seq)
t0 = ev[0][0]; pose0, cov0 = start(seq, t0, rng)
loc = MapLocalizer(m, pose0, cov0)
p = subprocess.Popen(['./arbiter_server'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def ask(l):
    p.stdin.write(l + '\n'); p.stdin.flush(); return [float(v) for v in p.stdout.readline().split()]
p.stdin.write(f'I {t0} {pose0[0]} {pose0[1]} {pose0[2]} 0.3 0.06\n')
tp = t0; pts = None; last_epoch = t0
for t, kind, i in ev:
    if t > tp:
        d, dyaw, *_ = delta = dr.delta(tp, t); p.stdin.write(f'P {t} {d[0]} {d[1]} {dyaw}\n')
    if kind == 0:
        pts = seq.scan2d(i)
        if t > tp: loc.step(delta, pts)
    elif t > tp: loc.f.predict(delta)
    if (kind == 1 or t - last_epoch >= 1.5) and pts is not None:
        z, R, q = loc.output(); g = seq.gps[i] if kind == 1 else None
        line = f'E {t} 1 {z[0]} {z[1]} {z[2]} {R[0,0]} {R[1,1]} {R[2,2]} {q} ' + (f'1 {g[1]} {g[2]} {g[3]} {g[4]}' if g is not None else '0 0 0 1 1')
        r = ask(line); last_epoch = t
        gt = seq.gt_at(np.array([t]))[0]
        e = np.hypot(r[0]-gt[0], r[1]-gt[1]); el = np.hypot(z[0]-gt[0], z[1]-gt[1])
        ge = np.hypot(g[1]-gt[0], g[2]-gt[1]) if g is not None else -1
        flag = ''
        if r[10] > 0.5:
            ok = loc.reset(np.array(r[11:14]), np.diag(r[14:17]), pts); p.stdin.write(f'R {t}\n'); flag = f'RESET ok={ok} sig={np.sqrt(r[14]):.2f}'
        print(f'{t-t0:6.1f} err {e:6.2f} | L err {el:6.2f} q {q:.2f} sig {np.sqrt(R[0,0]):.3f} st {int(r[6])} | gnss err {ge:5.2f} sig {np.sqrt(g[3]) if g is not None else -1:5.2f} ok {int(r[7])} bias {r[8]:.1f},{r[9]:.1f} {flag}')
    tp = t
