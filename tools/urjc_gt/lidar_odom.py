"""Lidar odometry (VGICP scan-to-local-map, deskewed, seeded by wheel odometry + IMU).

Output: per-scan base_link poses in an odometry-like world frame (first scan = identity
in x/y/yaw, IMU roll/pitch).
"""
import sys, time
import numpy as np
import small_gicp
from scipy.spatial.transform import Rotation as R
from se3 import T_from, inv, log, exp_scaled, interp_poses

name = sys.argv[1]
basic = np.load(name + '_basic.npz')
scans = np.load(name + '_scans.npz')
stamps, offsets, pts = scans['stamps'], scans['offsets'], scans['pts']

T_bl_laser = T_from(np.eye(3), [-0.118, 0.0, 0.385 + 0.064])

# Prior motion source: wheel odometry (planar x, y, yaw) + IMU (roll, pitch, yaw rate).
odom = basic['odom']; imu = basic['imu']
o_t = odom[:, 1] * 1e-9; i_t = imu[:, 1] * 1e-9
# Build 3D prior poses: orientation from IMU (full quaternion is not stored; use rpy), position
# from integrating the odometry's planar motion along the IMU-tilted heading.
imu_rpy = imu[:, 2:5]
yaw_imu = np.unwrap(imu_rpy[:, 2])
def imu_R(t):
    r = np.interp(t, i_t, imu_rpy[:, 0]); p = np.interp(t, i_t, imu_rpy[:, 1]); y = np.interp(t, i_t, yaw_imu)
    return R.from_euler('xyz', np.stack([r, p, y], axis=-1)).as_matrix()
# Odometry increments in the odom frame -> body frame distances
dx = np.diff(odom[:, 2]); dy = np.diff(odom[:, 3]); oyaw = odom[:, 5]
body_fwd = np.cos(oyaw[:-1]) * dx + np.sin(oyaw[:-1]) * dy
body_lat = -np.sin(oyaw[:-1]) * dx + np.cos(oyaw[:-1]) * dy
tm = 0.5 * (o_t[1:] + o_t[:-1])
Rm = imu_R(tm)
step = np.einsum('nij,nj->ni', Rm, np.stack([body_fwd, body_lat, np.zeros_like(body_fwd)], axis=1))
pos = np.vstack([np.zeros(3), np.cumsum(step, axis=0)])
prior_T = np.tile(np.eye(4), (len(o_t), 1, 1))
prior_T[:, :3, :3] = imu_R(o_t)
prior_T[:, :3, 3] = pos

def prior_at(t):
    return interp_poses(o_t, prior_T, np.atleast_1d(t))

voxelmap = small_gicp.GaussianVoxelMap(1.0)
voxelmap.set_lru(horizon=100, clear_cycle=10)
N = len(stamps)
poses = np.zeros((N, 4, 4))
info = np.zeros((N, 4))  # error, inliers, iterations, num points
T_prev = None
t_prev = None
P_prev = None
tic = time.time()
for k in range(N):
    t = stamps[k] * 1e-9
    seg = pts[offsets[k]:offsets[k + 1]]
    p_l = seg[:, :3].astype(np.float64)
    tr = seg[:, 3].astype(np.float64)
    p_b = (T_bl_laser[:3, :3] @ p_l.T).T + T_bl_laser[:3, 3]
    P_now = prior_at(t)[0]
    if T_prev is None:
        T_pred = np.eye(4)
        T_pred[:3, :3] = P_now[:3, :3]  # roll/pitch from IMU; yaw kept from IMU too
        D = np.eye(4)
    else:
        D = inv(P_prev) @ P_now            # prior motion between scan ends
        T_pred = T_prev @ D
    # Deskew: point at time t+tr seen from the end-of-scan frame
    dt = max(t - t_prev, 1e-3) if t_prev is not None else 0.1
    rv, tv = log(D)
    s = tr / dt
    Rs, ts = exp_scaled(rv, tv, s)
    p_d = np.einsum('nij,nj->ni', Rs, p_b) + ts
    src = small_gicp.PointCloud(p_d)
    src, _tree = small_gicp.preprocess_points(p_d, downsampling_resolution=0.25, num_neighbors=10, num_threads=8)
    if T_prev is None:
        T = T_pred
    else:
        res = small_gicp.align(voxelmap, src, T_pred, max_correspondence_distance=1.0,
                               num_threads=8, max_iterations=30)
        T = res.T_target_source
        info[k] = (res.error, res.num_inliers, res.iterations, src.size())
    voxelmap.insert(src, T)
    poses[k] = T
    T_prev, t_prev, P_prev = T, t, P_now
    if k % 500 == 0:
        print('%s %d/%d  %.1fs  pos %s  inl %d/%d' % (name, k, N, time.time() - tic, np.round(T[:3, 3], 2), info[k, 1], info[k, 3]), flush=True)
np.savez(name + '_lio.npz', stamps=stamps, poses=poses, info=info)
print('done', time.time() - tic)
