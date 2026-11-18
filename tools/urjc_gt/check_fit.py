import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gps_fit import fit_traj, gps_utm
from se3 import yaw_of
fig, axes = plt.subplots(2, 3, figsize=(20, 11))
for row, name in enumerate(['p00', 'p03']):
    lio = np.load(name + '_lio.npz'); basic = np.load(name + '_basic.npz')
    tt = lio['stamps'] * 1e-9; P = lio['poses']; xy = P[:, :2, 3]; gps = basic['gps']; imu = basic['imu']
    Rm, t, rms, res, sel, keep = fit_traj(tt, xy, gps, delay=0.0)
    xy_utm = (Rm @ xy.T).T + t
    G = gps_utm(gps)
    sig = np.sqrt(gps[:, 6])
    ax = axes[row, 0]
    ax.plot(xy_utm[:, 0] - t[0], xy_utm[:, 1] - t[1], 'k-', lw=1, label='lidar odom (rigid fit)')
    sc = ax.scatter(G[:, 0] - t[0], G[:, 1] - t[1], c=np.clip(sig, 0, 10), s=8, cmap='jet')
    plt.colorbar(sc, ax=ax); ax.set_aspect('equal'); ax.set_title(name + ' rms %.2f' % rms); ax.legend()
    gt = gps[:, 0] * 1e-9
    A = np.stack([np.interp(gt, tt, xy_utm[:, i]) for i in range(2)], axis=1)
    err = np.linalg.norm(A - G, axis=1)
    ax = axes[row, 1]
    ax.plot(gt - tt[0], err, label='|gps - lidar|'); ax.plot(gt - tt[0], sig, label='gps sigma')
    ax.set_ylim(0, 30); ax.grid(); ax.legend()
    # IMU yaw vs lidar yaw
    ly = np.unwrap(np.array([yaw_of(T) for T in P]))
    iy = np.unwrap(imu[:, 4])
    iy_i = np.interp(tt, imu[:, 1] * 1e-9, iy)
    ax = axes[row, 2]
    ax.plot(tt - tt[0], np.degrees(iy_i - ly), label='imu yaw - lidar yaw (deg)')
    ax.plot(tt - tt[0], P[:, 2, 3] * 10, label='lidar z x10')
    ax.grid(); ax.legend()
    print(name, 'imu-lidar yaw drift: start %.2f end %.2f deg' % (np.degrees(iy_i[0] - ly[0]), np.degrees(iy_i[-1] - ly[-1])))
plt.tight_layout(); plt.savefig('fit_check.png', dpi=70)
