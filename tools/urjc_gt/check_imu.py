import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from se3 import yaw_of
fig, axes = plt.subplots(2, 1, figsize=(14, 9))
for ax, name in zip(axes, ['p00', 'p03']):
    lio = np.load(name + '_lio.npz'); basic = np.load(name + '_basic.npz')
    tt = lio['stamps'] * 1e-9; P = lio['poses']; imu = basic['imu']; odom = basic['odom']
    it = imu[:, 1] * 1e-9
    gyro_yaw = np.concatenate([[0], np.cumsum(0.5 * (imu[1:, 5] + imu[:-1, 5]) * np.diff(it))])
    ly = np.unwrap(np.array([yaw_of(T) for T in P]))
    iy = np.unwrap(imu[:, 4])
    oy = np.unwrap(odom[:, 5])
    t0 = tt[0]
    ax.plot(tt - t0, np.degrees(ly - ly[0]), 'k', label='lidar yaw')
    ax.plot(it - t0, np.degrees(iy - iy[0]), 'r', label='imu orientation yaw')
    ax.plot(it - t0, np.degrees(gyro_yaw), 'b--', label='gyro integrated')
    ax.plot(odom[:, 1] * 1e-9 - t0, np.degrees(oy - oy[0]), 'g:', label='wheel odom yaw')
    ax.legend(); ax.grid(); ax.set_title(name)
    g_i = np.interp(tt, it, gyro_yaw); o_i = np.interp(tt, odom[:, 1] * 1e-9, oy - oy[0])
    print(name, 'end drift vs lidar: gyro %.1f deg, wheel odom %.1f deg, imu ori %.1f deg' % (
        np.degrees(g_i[-1] - (ly[-1] - ly[0])), np.degrees(o_i[-1] - (ly[-1] - ly[0])), np.degrees(np.interp(tt[-1], it, iy - iy[0]) - (ly[-1] - ly[0]))))
plt.tight_layout(); plt.savefig('imu_check.png', dpi=70)
