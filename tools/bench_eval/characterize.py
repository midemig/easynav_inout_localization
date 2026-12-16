import numpy as np
from benchlib import LEVER, Seq, rot, sequences, wrap
print('seq     dur  odom:%dist yaw_drift[deg/min] gyro_drift | gnss out: med p95 nees<1s% | in: fix% med | reported sigma out/in')
import sys
for n in (sys.argv[1:] or sequences()):
    s = Seq(n)
    o, g = s.odom, s.gt
    T = o[-1, 0] - o[0, 0]
    gt_o = s.gt_at(o[:, 0])
    d_gt = np.sum(np.hypot(*np.diff(gt_o[:, :2], axis=0).T))
    d_od = np.sum(np.hypot(*np.diff(o[:, 1:3], axis=0).T))
    yaw_err = wrap((np.unwrap(o[:, 3])[-1] - np.unwrap(o[:, 3])[0]) - (gt_o[-1, 2] - gt_o[0, 2]))
    gy = np.cumsum(s.imu[:-1, 1] * np.diff(s.imu[:, 0]))
    gti = s.gt_at(s.imu[:, 0])
    gyro_err = gy[-1] - (gti[-1, 2] - gti[0, 2])
    G = s.gps
    row = f'{n} {T:5.0f}  {100*(d_od/d_gt-1):+5.1f}% {np.degrees(yaw_err)/T*60:+6.2f} {np.degrees(gyro_err)/T*60:+6.2f} |'
    if len(G):
        gg = s.gt_at(G[:, 0])
        ant = gg[:, :2] + np.stack([rot(a) @ LEVER for a in gg[:, 2]])
        e = G[:, 1:3] - ant
        he = np.hypot(*e.T)
        sig = np.sqrt(G[:, 3] + G[:, 4])
        lab = s.label_at(G[:, 0])
        fix = G[:, 6] >= 0
        out, inn = (lab == 2) & fix, (lab == 0)
        if out.sum():
            row += f' {np.median(he[out]):5.2f} {np.percentile(he[out],95):5.2f} {100*np.mean(he[out]<sig[out]):3.0f}% |'
        else:
            row += '   -     -    -  |'
        if inn.sum():
            row += f' {100*np.mean(fix[inn]):3.0f}% {np.median(he[inn & fix]) if (inn&fix).sum() else np.nan:6.1f} |'
        else:
            row += '   -     -   |'
        row += f' {np.median(sig[out]) if out.sum() else np.nan:5.2f} / {np.median(sig[inn&fix]) if (inn&fix).sum() else np.nan:5.1f}'
    print(row)
