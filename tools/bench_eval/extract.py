"""Extract a bench sequence (or a real URJC bag) into a compact npz for the offline evaluation.

    python extract.py <seq dir | bag dir> <out.npz> [--lidar /front_laser/points] [--every 2]

Contents: odom (t, x, y, yaw, v, w), imu (t, gyro z, roll, pitch), gps (t, east, north in the map frame, cov
ee, nn, en, status), gt (t, x, y, yaw) and labels if present, scans (5 Hz, base_footprint frame, gravity
aligned with the IMU's roll / pitch, voxel 0.25 m, as int16 centimetres) with their stamps and offsets.
"""
import argparse
import os
import sys

import numpy as np
import yaml

GNSS_SIM = os.environ.get('GNSS_SIM', os.path.expanduser('~/gnss_sim_ws/src/gnss_sim'))
sys.path[:0] = [os.path.join(GNSS_SIM, 'gnss_sim_core'), os.path.join(GNSS_SIM, 'gnss_sim_tools')]
from gnss_sim_tools.bagio import read_messages  # noqa: E402

FRAMES = yaml.safe_load(open(os.path.join(GNSS_SIM, 'data/urjc/frames.yaml')))


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def roll_pitch(q):
    x, y, z, w = q
    return (np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))


def latlon_to_map(lat, lon):
    """geodetic -> map frame (through the Gazebo world's ENU, as the bench's ground truth)."""
    import pymap3d
    lat0, lon0 = FRAMES['world_latlon']
    e, n, _ = pymap3d.geodetic2enu(lat, lon, 0.0, lat0, lon0, 0.0)
    c, s = np.cos(FRAMES['map2world_conv_rad']), np.sin(FRAMES['map2world_conv_rad'])
    xy = np.stack([e, n], -1) @ np.array([[c, s], [-s, c]]) + np.array(FRAMES['map2world_t0'])
    return xy, (c, s)


def static_tf(bag, parent, child):
    tfs = {}
    for _, _, m in read_messages(bag, ['/tf_static']):
        for t in m.transforms:
            T = np.eye(4)
            r, p = t.transform.rotation, t.transform.translation
            T[:3, :3] = quat_R([r.x, r.y, r.z, r.w])
            T[:3, 3] = [p.x, p.y, p.z]
            tfs[t.child_frame_id.lstrip('/')] = (t.header.frame_id.lstrip('/'), T)
    T = np.eye(4)
    f = child
    while f != parent:
        if f not in tfs:
            raise RuntimeError(f'no static tf {parent} -> {child} (stuck at {f}); have {sorted(tfs)}')
        par, Tf = tfs[f]
        T = Tf @ T
        f = par
    return T


def cloud_xyz(m):
    off = {f.name: f.offset for f in m.fields}
    n = m.width * m.height
    raw = np.frombuffer(m.data, np.uint8).reshape(n, m.point_step)
    xyz = np.stack([raw[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0] for k in 'xyz'], 1)
    return xyz[np.isfinite(xyz).all(1)]


def voxel(p, size):
    k = np.floor(p / size).astype(np.int64)
    key = (k[:, 0] * 73856093) ^ (k[:, 1] * 19349663) ^ (k[:, 2] * 83492791)
    _, i = np.unique(key, return_index=True)
    return p[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--lidar', default='/front_laser/points')
    ap.add_argument('--odom', default='/robotnik_base_control/odom')
    ap.add_argument('--imu', default='/imu/data')
    ap.add_argument('--gps', default='/gps/fix')
    ap.add_argument('--base', default='base_footprint')
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--max-range', type=float, default=40.0)
    ap.add_argument('--real', action='store_true', help='real robot bag: no gravity alignment here (roll / pitch per scan stored), receive times')
    a = ap.parse_args()
    bag = os.path.join(a.src, 'bag') if os.path.isdir(os.path.join(a.src, 'bag')) else a.src

    odom, imu, gps, scans, st, rp, all_t = [], [], [], [], [], [], []
    T_bl = None
    n = 0
    for topic, lt, m in read_messages(bag, [a.odom, a.imu, a.gps, a.lidar]):
        if topic == a.odom:
            p, q = m.pose.pose.position, m.pose.pose.orientation
            odom.append((stamp(m.header), p.x, p.y, yaw_of([q.x, q.y, q.z, q.w]),
                         m.twist.twist.linear.x, m.twist.twist.angular.z))
        elif topic == a.imu:
            q = m.orientation
            r, p = roll_pitch([q.x, q.y, q.z, q.w])
            imu.append((stamp(m.header), m.angular_velocity.z, r, p))
        elif topic == a.gps:
            c = m.position_covariance
            gps.append((lt * 1e-9 if a.real else stamp(m.header), m.latitude, m.longitude, c[0], c[4], c[1], m.status.status))
        else:
            n += 1
            all_t.append(stamp(m.header))
            if (n - 1) % a.every:
                continue
            if T_bl is None:
                T_bl = static_tf(bag, a.base, m.header.frame_id.lstrip('/'))
            p = cloud_xyz(m)
            r = np.linalg.norm(p, axis=1)
            p = p[(r > 0.8) & (r < a.max_range)]
            p = p @ T_bl[:3, :3].T + T_bl[:3, 3]
            rp.append(imu[-1][2:4] if imu else (0.0, 0.0))
            if imu and not a.real:                      # gravity aligned
                _, _, ro, pi = imu[-1]
                cr, sr, cp, sp = np.cos(ro), np.sin(ro), np.cos(pi), np.sin(pi)
                Rg = np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])
                p = p @ Rg.T
            p = voxel(p, 0.25)
            scans.append(np.round(p * 100).astype(np.int16))
            st.append(stamp(m.header))
    odom, imu, gps = np.array(odom), np.array(imu), np.array(gps)
    out = dict(scan_rp=np.array(rp), all_scan_t=np.array(all_t), odom=odom, imu=imu, scan_t=np.array(st), scan_off=np.cumsum([0] + [len(s) for s in scans]),
               scan_pts=np.concatenate(scans))
    if len(gps):
        xy, (c, s) = latlon_to_map(gps[:, 1], gps[:, 2])
        # covariance ENU -> map (rotation by the grid convergence: negligible but exact)
        Rm = np.array([[c, s], [-s, c]]).T
        C = np.stack([np.stack([gps[:, 3], gps[:, 5]], -1), np.stack([gps[:, 5], gps[:, 4]], -1)], -2)
        C = Rm.T @ C @ Rm
        out['gps'] = np.column_stack([gps[:, 0], xy, C[:, 0, 0], C[:, 1, 1], C[:, 0, 1], gps[:, 6]])
    gtf = os.path.join(a.src, 'gt_map.tum')
    if os.path.exists(gtf):
        g = np.loadtxt(gtf)
        out['gt'] = np.column_stack([g[:, 0], g[:, 1], g[:, 2], [yaw_of(q) for q in g[:, 4:8]]])[::5]
        lab = np.genfromtxt(os.path.join(a.src, 'labels.csv'), delimiter=',', skip_header=1, dtype=str)
        out['label_t'] = lab[::5, 0].astype(float)
        out['label'] = np.array([{'in': 0, 'covered': 1, 'out': 2}[c] for c in lab[::5, 1]], np.int8)
    np.savez_compressed(a.out, **out)
    print(a.out, 'odom', len(odom), 'imu', len(imu), 'gps', len(gps), 'scans', len(scans),
          'pts/scan', len(out['scan_pts']) // max(len(scans), 1))


if __name__ == '__main__':
    main()
