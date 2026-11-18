#!/usr/bin/env python3
"""Converts an i2Nav-Robot sequence (ROS1 bag + text files) into a ROS2 bag that EasyNav replays
as it does the Summit XL bags, plus its ground truth in the localizers' map frame.

usage: i2nav_to_ros2.py --raw <dir with <seq>.bag and text files> --seq <seq>
                        --calib calibration.yaml --odo-speed <seq>_ODO_SPEED.txt --out <dir>
                        [--georef georef.yaml] [--at128] [--start S] [--duration S]

Output (<out>/):
- <seq>/ : ROS2 bag (sqlite3) with
    /points            sensor_msgs/PointCloud2  Mid360 (x, y, z, intensity), frame mid360
    /hesai/at128/points (only with --at128)     frame at128
    /imu/data          sensor_msgs/Imu          ADIS16465 in FLU, frame imu_link, gyro bias from the
                                                 still start removed, orientation from a
                                                 complementary filter (gravity + gyro; yaw from the
                                                 initial heading in the map frame, then the gyro only)
    /gps/fix           sensor_msgs/NavSatFix    u-blox F9P (single point), frame gps_link
    /gps/rtk/fix       sensor_msgs/NavSatFix    NovAtel OEM719 (RTK), frame gps_link
    /odom, /tf         nav_msgs/Odometry, odom -> base_footprint: chassis speed (the dataset's
                                                 ODO_SPEED) + ADIS16465 gyro, 50 Hz
    /tf_static         base_footprint -> base_link, imu_link, gps_link, mid360, at128 (latched)
    /ground_truth/odom nav_msgs/Odometry        ground truth of base_footprint in the map frame
- <seq>_gt_map.tum : ground truth of base_footprint in the map frame (UNIX time, TUM format).
- georef.yaml      : the map frame's origin (lat, lon, alt) and the fit of the ground truth's
                     local NED frame to it (from the OEM719 RTK fixes). Reused with --georef so
                     that several sequences share one map frame.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability
from rosbags.interfaces import QosTime
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from i2nav_common import (Calibration, F, MapFrame, R_to_quat_xyzw, T_from, gps_to_unix,
                          load_pos, load_trajectory, quat_xyzw_to_R, rpy_to_quat_xyzw,
                          unix_to_gps)

TS = get_typestore(Stores.ROS2_LYRICAL)
M = TS.types
Header = M['std_msgs/msg/Header']
Time = M['builtin_interfaces/msg/Time']

# Livox CustomPoint, ROS1 serialization: offset_time u32, x y z f32, reflectivity tag line u8
LIVOX_POINT = np.dtype([('offset_time', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                        ('reflectivity', 'u1'), ('tag', 'u1'), ('line', 'u1')])


def stamp(ns):
    return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def header(ns, frame):
    return Header(stamp=stamp(ns), frame_id=frame)


def tf_msg(ns, parent, child, T):
    q = R_to_quat_xyzw(T[:3, :3])
    return M['geometry_msgs/msg/TransformStamped'](
        header=header(ns, parent), child_frame_id=child,
        transform=M['geometry_msgs/msg/Transform'](
            translation=M['geometry_msgs/msg/Vector3'](x=T[0, 3], y=T[1, 3], z=T[2, 3]),
            rotation=M['geometry_msgs/msg/Quaternion'](x=q[0], y=q[1], z=q[2], w=q[3])))


def odom_msg(ns, frame, child, xyz, q, v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), pose_cov=None):
    cov = np.zeros(36) if pose_cov is None else np.asarray(pose_cov, dtype=np.float64)
    return M['nav_msgs/msg/Odometry'](
        header=header(ns, frame), child_frame_id=child,
        pose=M['geometry_msgs/msg/PoseWithCovariance'](
            pose=M['geometry_msgs/msg/Pose'](
                position=M['geometry_msgs/msg/Point'](x=xyz[0], y=xyz[1], z=xyz[2]),
                orientation=M['geometry_msgs/msg/Quaternion'](x=q[0], y=q[1], z=q[2], w=q[3])),
            covariance=cov),
        twist=M['geometry_msgs/msg/TwistWithCovariance'](
            twist=M['geometry_msgs/msg/Twist'](
                linear=M['geometry_msgs/msg/Vector3'](x=v[0], y=v[1], z=v[2]),
                angular=M['geometry_msgs/msg/Vector3'](x=w[0], y=w[1], z=w[2])),
            covariance=np.diag([0.01, 0.01, 1e-4, 1e-4, 1e-4, 0.01]).flatten()))


def qos(latched=False):
    zero = QosTime(sec=0, nsec=0)
    return [Qos(history=QosHistory.KEEP_LAST, depth=1 if latched else 10,
                reliability=QosReliability.RELIABLE,
                durability=QosDurability.TRANSIENT_LOCAL if latched else QosDurability.VOLATILE,
                deadline=zero, lifespan=zero, liveliness=QosLiveliness.AUTOMATIC,
                liveliness_lease_duration=zero, avoid_ros_namespace_conventions=False)]


def livox_to_cloud(raw, ns, frame):
    """Livox CustomMsg (raw ROS1 bytes) to PointCloud2 (x, y, z, intensity), dropping the
    points at the origin (no return)."""
    off = 4 + 8  # seq, stamp
    flen = int.from_bytes(raw[off:off + 4], 'little')
    off += 4 + flen
    off += 8 + 4 + 1 + 3  # timebase, point_num, lidar_id, rsvd[3]
    n = int.from_bytes(raw[off:off + 4], 'little')
    off += 4
    pts = np.frombuffer(raw, dtype=LIVOX_POINT, count=n, offset=off)
    keep = (pts['x'] ** 2 + pts['y'] ** 2 + pts['z'] ** 2) > 0.01
    pts = pts[keep]
    out = np.empty(len(pts), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                    ('intensity', '<f4')])
    out['x'], out['y'], out['z'] = pts['x'], pts['y'], pts['z']
    out['intensity'] = pts['reflectivity']
    PF = M['sensor_msgs/msg/PointField']
    fields = [PF(name=n_, offset=4 * i, datatype=PF.FLOAT32, count=1)
              for i, n_ in enumerate(('x', 'y', 'z', 'intensity'))]
    return M['sensor_msgs/msg/PointCloud2'](
        header=header(ns, frame), height=1, width=len(out), fields=fields, is_bigendian=False,
        point_step=16, row_step=16 * len(out), data=out.view(np.uint8), is_dense=True)


class AttitudeFilter:
    """Complementary filter: roll and pitch from gravity, yaw from the gyro only."""

    def __init__(self, gain=0.01, yaw0=0.0):
        self.gain = gain
        self.yaw0 = yaw0
        self.R = None
        self.last = None

    def update(self, t, w, a):
        if self.R is None:
            g = a / np.linalg.norm(a)
            roll, pitch = math.atan2(g[1], g[2]), math.atan2(-g[0], math.hypot(g[1], g[2]))
            self.R = quat_xyzw_to_R(rpy_to_quat_xyzw(roll, pitch, self.yaw0))
            self.last = t
            return self.R
        dt = t - self.last
        self.last = t
        if not 0 < dt < 0.5:
            return self.R
        th = w * dt
        ang = np.linalg.norm(th)
        if ang > 1e-12:
            k = th / ang
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            self.R = self.R @ (np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K)
        # Tilt correction towards the measured gravity, only when it is about 1 g
        na = np.linalg.norm(a)
        if abs(na - 9.81) < 0.5:
            g_world = self.R @ (a / na)
            corr = np.cross(g_world, [0.0, 0.0, 1.0])
            c = np.linalg.norm(corr)
            if c > 1e-9:
                ang = math.asin(min(c, 1.0)) * self.gain
                k = corr / c
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                self.R = (np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K) @ self.R
        u, _, vt = np.linalg.svd(self.R)
        self.R = u @ vt
        return self.R


def rtk_from_bag(reader):
    """The OEM719 fixes of the bag as the .pos file's rows (t, lat, lon, alt, std x3), with the
    deviations from the fixes' covariance; their UNIX times apart."""
    conns = [c for c in reader.connections if c.topic == '/novatel/oem7/fix']
    rows, times = [], []
    for c, ts, data in reader.messages(connections=conns):
        m = reader.deserialize(data, c.msgtype)
        if m.status.status < 0 or m.position_covariance_type == 0:
            continue
        cov = m.position_covariance
        rows.append([0.0, m.latitude, m.longitude, m.altitude, math.sqrt(max(cov[4], 0.0)),
                     math.sqrt(max(cov[0], 0.0)), math.sqrt(max(cov[8], 0.0))])
        times.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
    return np.array(rows).reshape(-1, 7), np.array(times)


def fit_georef(traj_unix, traj, rtk_unix, rtk, calib, map_frame=None):
    """Fits the ground truth's local NED frame to the map frame with the OEM719 RTK fixes: a
    rotation about the vertical and a translation. Returns (yaw, t, MapFrame, rms, n)."""
    good = (rtk[:, 4] < 0.05) & (rtk[:, 5] < 0.05) & (rtk_unix > traj_unix[0]) & \
        (rtk_unix < traj_unix[-1])
    if good.sum() < 30:
        raise RuntimeError(f'only {good.sum()} RTK fixes with std < 5 cm to georeference')
    t_r = rtk_unix[good]
    # Antenna position in the local NED frame, at the fixes' times
    pos = np.stack([np.interp(t_r, traj_unix, traj[:, k]) for k in (1, 2, 3)], axis=1)
    idx = np.clip(np.searchsorted(traj_unix, t_r), 0, len(traj_unix) - 1)
    ant = np.array([pos[i] + quat_xyzw_to_R(traj[j, 4:8]) @ calib.gnss_lever_frd
                    for i, j in enumerate(idx)])
    ant_enu = np.stack([ant[:, 1], ant[:, 0], -ant[:, 2]], axis=1)
    if map_frame is None:
        g = np.argmax(good)
        map_frame = MapFrame(rtk[g, 1], rtk[g, 2], rtk[g, 3])
    meas = map_frame.from_geo(rtk[good, 1], rtk[good, 2], rtk[good, 3])
    # 2D Kabsch (rotation about z), refitted without the outliers (fixes that the receiver
    # reports at a few cm but are metres off, e.g. multipath next to buildings); then the
    # vertical offset
    a, b = ant_enu[:, :2], meas[:, :2]
    inl = np.ones(len(a), dtype=bool)
    for _ in range(20):
        ca, cb = a[inl].mean(0), b[inl].mean(0)
        H = (a[inl] - ca).T @ (b[inl] - cb)
        yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        txy = cb - Rz @ ca
        res = np.hypot(*((Rz @ a.T).T + txy - b).T)
        new = res < max(3.0 * np.median(res[inl]), 0.2)
        if (new == inl).all():
            break
        inl = new
    tz = float(np.median(meas[inl, 2] - ant_enu[inl, 2]))
    rms = float(np.sqrt((res[inl] ** 2).mean()))
    return yaw, np.array([txy[0], txy[1], tz]), map_frame, rms, int(inl.sum())


def gt_in_map(traj, yaw, t, calib):
    """Ground truth of base_footprint in the map frame: 4x4 poses."""
    T_ned_enu = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)  # NED -> ENU
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0],
                   [0, 0, 1]])
    out = np.empty((len(traj), 4, 4))
    for k, row in enumerate(traj):
        R_ned_frd = quat_xyzw_to_R(row[4:8])
        R_map_imu = Rz @ T_ned_enu @ R_ned_frd @ F       # IMU in FLU, in the map frame
        p_imu = Rz @ (T_ned_enu @ row[1:4]) + t
        T_map_imu = T_from(R_map_imu, p_imu)
        out[k] = T_map_imu @ np.linalg.inv(calib.T_bf_imu)
    return out


def integrate_odom(imu_t, imu_w, speed_t, speed_v):
    """Planar odometry: chassis speed along x, yaw rate from the gyro (FLU body rates)."""
    v = np.interp(imu_t, speed_t, speed_v, left=0.0, right=0.0)
    x = y = yaw = 0.0
    out = np.empty((len(imu_t), 5))  # x, y, yaw, v, wz
    for k in range(len(imu_t)):
        dt = imu_t[k] - imu_t[k - 1] if k else 0.0
        if not 0 <= dt < 0.5:
            dt = 0.0
        wz = imu_w[k, 2]
        yaw_mid = yaw + 0.5 * wz * dt
        x += v[k] * math.cos(yaw_mid) * dt
        y += v[k] * math.sin(yaw_mid) * dt
        yaw = math.remainder(yaw + wz * dt, 2 * math.pi)
        out[k] = (x, y, yaw, v[k], wz)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, type=Path)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--calib', required=True, type=Path)
    ap.add_argument('--odo-speed', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--georef', type=Path, help='reuse the map frame of this georef.yaml')
    ap.add_argument('--at128', action='store_true', help='also write the Hesai AT128 clouds')
    ap.add_argument('--start', type=float, default=0.0, help='seconds from the bag start')
    ap.add_argument('--duration', type=float, default=0.0, help='seconds (0: all)')
    args = ap.parse_args()

    seq, raw = args.seq, args.raw
    calib = Calibration(args.calib)
    args.out.mkdir(parents=True, exist_ok=True)
    bag_path = raw / f'{seq}.bag'

    with AnyReader([bag_path]) as reader:
        t0_ns = reader.start_time + int(args.start * 1e9)
        t1_ns = reader.end_time if args.duration <= 0 else t0_ns + int(args.duration * 1e9)
        week, _ = unix_to_gps(reader.start_time * 1e-9)
        print(f'{seq}: {reader.duration * 1e-9:.0f} s, GPS week {week}')
        for c in reader.connections:
            print(f'  {c.topic:40s} {c.msgtype:36s} {c.msgcount}')

        # Ground truth and georeferencing
        traj = load_trajectory(raw / f'{seq}_trajectory.csv')
        traj_unix = gps_to_unix(week, traj[:, 0])
        pos_file = raw / f'{seq}_OEM7_GNSS.pos'
        if pos_file.exists():
            rtk = load_pos(pos_file)
            rtk_unix = gps_to_unix(week, rtk[:, 0])
        else:
            rtk, rtk_unix = rtk_from_bag(reader)
            print(f'{pos_file.name} missing: {len(rtk)} OEM719 fixes from the bag')
        map_frame = None
        if args.georef:
            g = yaml.safe_load(open(args.georef))
            map_frame = MapFrame(g['latitude_origin'], g['longitude_origin'], g['altitude_origin'])
        yaw, t, map_frame, rms, n = fit_georef(traj_unix, traj, rtk_unix, rtk, calib, map_frame)
        print(f'georeference: yaw {math.degrees(yaw):.3f} deg, t {t.round(3)}, '
              f'RMS {rms:.3f} m on {n} RTK fixes (outliers left out)')
        gt = gt_in_map(traj, yaw, t, calib)
        if not args.georef:
            # Ground of the start at z = 0: the altitude origin goes to the floor
            z0 = gt[0, 2, 3]
            map_frame = MapFrame(map_frame.lat0, map_frame.lon0, map_frame.alt0 + z0)
            t[2] -= z0
            gt[:, 2, 3] -= z0
        georef = {'sequence': seq, 'latitude_origin': float(map_frame.lat0),
                  'longitude_origin': float(map_frame.lon0),
                  'altitude_origin': float(map_frame.alt0),
                  'ned_to_map_yaw_deg': float(math.degrees(yaw)),
                  'ned_to_map_translation': [float(v) for v in t],
                  'fit_rms_m': rms, 'fit_fixes': n, 'gps_week': int(week)}
        with open(args.out / f'{seq}_georef.yaml', 'w') as f:
            yaml.safe_dump(georef, f, sort_keys=False)
        q_gt = R_to_quat_xyzw(gt[:, :3, :3])
        with open(args.out / f'{seq}_gt_map.tum', 'w') as f:
            f.write('# t(unix) x y z qx qy qz qw: base_footprint in the map frame\n')
            for k in range(len(gt)):
                f.write(f'{traj_unix[k]:.6f} ' + ' '.join(f'{v:.4f}' for v in gt[k, :3, 3]) +
                        ' ' + ' '.join(f'{v:.7f}' for v in q_gt[k]) + '\n')

        # IMU (FLU) and odometry, first pass over the IMU topic
        imu_conn = [c for c in reader.connections if c.topic == '/adi/adis16465/imu']
        imu_t, imu_w, imu_a = [], [], []
        for c, ts, data in reader.messages(connections=imu_conn):
            m = reader.deserialize(data, c.msgtype)
            s = m.header.stamp
            imu_t.append(s.sec + s.nanosec * 1e-9)
            w = m.angular_velocity
            a = m.linear_acceleration
            imu_w.append(F @ [w.x, w.y, w.z])
            imu_a.append(F @ [a.x, a.y, a.z])
        imu_t, imu_w, imu_a = np.array(imu_t), np.array(imu_w), np.array(imu_a)
        print(f'IMU: {len(imu_t)} samples, mean acc (FLU) {imu_a[:400].mean(0).round(3)}')
        if imu_a[:400, 2].mean() < 0:
            # The driver gives the gravity as -g on down: in ROS the specific force is +g on up
            imu_a = -imu_a
            print('  accelerations negated to ROS (specific force)')
        spd = np.loadtxt(args.odo_speed)
        spd_unix = gps_to_unix(week, spd[:, 0])
        # Gyro bias (with the Earth's rate) from the robot standing still at the start, as a
        # robot's IMU driver calibrates it: only the IMU and the wheels, not the ground truth
        moving = np.nonzero(np.abs(spd[:, 1]) > 0.01)[0]
        t_still = min(spd_unix[moving[0]] if len(moving) else spd_unix[-1], imu_t[0] + 60.0) - 1.0
        still = imu_t < t_still
        if t_still - imu_t[0] >= 5.0:
            bias = imu_w[still].mean(axis=0)
            imu_w = imu_w - bias
            print(f'gyro bias from {t_still - imu_t[0]:.0f} s still: '
                  f'{np.degrees(bias).round(4)} deg/s')
        else:
            print('the robot does not stand still at the start: no gyro bias removed')
        odo = integrate_odom(imu_t, imu_w, spd_unix, spd[:, 1])
        # The yaw starts at the robot's heading in the map frame at the start (ground truth), as
        # the initial pose given to the localizers: the IMU has no magnetometer, and the
        # localizers expect an absolute yaw (the Summit's IMU gives it). Then only the gyro.
        q0 = R_to_quat_xyzw(gt[0, :3, :3])
        yaw0 = math.atan2(2 * (q0[3] * q0[2] + q0[0] * q0[1]), 1 - 2 * (q0[1] ** 2 + q0[2] ** 2))
        att = AttitudeFilter(yaw0=yaw0)
        print(f'IMU yaw starts at the initial heading {math.degrees(yaw0):.1f} deg')
        imu_q = np.array([R_to_quat_xyzw(att.update(imu_t[k], imu_w[k], imu_a[k]))
                          for k in range(len(imu_t))])

        conns = {}
        out_bag = args.out / seq
        with Writer(out_bag, version=9) as w:
            def conn(topic, msgtype, latched=False):
                if topic not in conns:
                    conns[topic] = w.add_connection(topic, msgtype, typestore=TS,
                                                    offered_qos_profiles=qos(latched))
                return conns[topic]

            def put(topic, msgtype, ns, msg, latched=False):
                w.write(conn(topic, msgtype, latched), ns, TS.serialize_cdr(msg, msgtype))

            TFM = 'tf2_msgs/msg/TFMessage'
            put('/tf_static', TFM, t0_ns, M[TFM](transforms=[
                tf_msg(t0_ns, 'base_footprint', child, T)
                for child, T in calib.static_transforms().items()]), latched=True)

            # Odometry and IMU at their own rates (IMU 200 Hz, odometry 50 Hz)
            for k in range(len(imu_t)):
                ns = int(imu_t[k] * 1e9)
                if ns < t0_ns or ns > t1_ns:
                    continue
                put('/imu/data', 'sensor_msgs/msg/Imu', ns, M['sensor_msgs/msg/Imu'](
                    header=header(ns, 'imu_link'),
                    orientation=M['geometry_msgs/msg/Quaternion'](
                        x=imu_q[k, 0], y=imu_q[k, 1], z=imu_q[k, 2], w=imu_q[k, 3]),
                    orientation_covariance=np.diag([1e-3, 1e-3, 1e-1]).flatten(),
                    angular_velocity=M['geometry_msgs/msg/Vector3'](
                        x=imu_w[k, 0], y=imu_w[k, 1], z=imu_w[k, 2]),
                    angular_velocity_covariance=np.diag([1e-5] * 3).flatten(),
                    linear_acceleration=M['geometry_msgs/msg/Vector3'](
                        x=imu_a[k, 0], y=imu_a[k, 1], z=imu_a[k, 2]),
                    linear_acceleration_covariance=np.diag([1e-3] * 3).flatten()))
                if k % 4 == 0:
                    x, y, yw, v, wz = odo[k]
                    q = rpy_to_quat_xyzw(0.0, 0.0, yw)
                    put('/odom', 'nav_msgs/msg/Odometry', ns,
                        odom_msg(ns, 'odom', 'base_footprint', (x, y, 0.0), q, (v, 0, 0),
                                 (0, 0, wz)))
                    T = T_from(quat_xyzw_to_R(q), [x, y, 0.0])
                    put('/tf', TFM, ns,
                        M[TFM](transforms=[tf_msg(ns, 'odom', 'base_footprint', T)]))

            # Ground truth, 10 Hz
            step = max(1, int(round(0.1 / np.median(np.diff(traj_unix)))))
            for k in range(0, len(gt), step):
                ns = int(traj_unix[k] * 1e9)
                if t0_ns <= ns <= t1_ns:
                    put('/ground_truth/odom', 'nav_msgs/msg/Odometry', ns,
                        odom_msg(ns, 'map', 'base_footprint', gt[k, :3, 3], q_gt[k]))

            # Sensors from the bag, with their own stamps
            topics = {'/livox/mid360/points', '/ublox/f9p/fix', '/novatel/oem7/fix'}
            if args.at128:
                topics.add('/hesai/at128/points')
            sel = [c for c in reader.connections if c.topic in topics]
            n_clouds = 0
            for c, ts, data in reader.messages(connections=sel, start=t0_ns, stop=t1_ns):
                if c.topic == '/livox/mid360/points':
                    sec, nsec = np.frombuffer(data, '<u4', 2, 4)
                    ns = int(sec) * 1_000_000_000 + int(nsec)
                    put('/points', 'sensor_msgs/msg/PointCloud2', ns,
                        livox_to_cloud(bytes(data), ns, 'mid360'))
                    n_clouds += 1
                    if n_clouds % 1000 == 0:
                        print(f'  {n_clouds} Mid360 clouds')
                    continue
                m = reader.deserialize(data, c.msgtype)
                s = m.header.stamp
                ns = s.sec * 1_000_000_000 + s.nanosec
                if c.topic == '/hesai/at128/points':
                    PF = M['sensor_msgs/msg/PointField']
                    put('/hesai/at128/points', 'sensor_msgs/msg/PointCloud2', ns,
                        M['sensor_msgs/msg/PointCloud2'](
                            header=header(ns, 'at128'), height=m.height, width=m.width,
                            fields=[PF(name=f.name, offset=f.offset, datatype=f.datatype,
                                       count=f.count) for f in m.fields],
                            is_bigendian=m.is_bigendian, point_step=m.point_step,
                            row_step=m.row_step, data=m.data, is_dense=m.is_dense))
                    continue
                topic = '/gps/fix' if c.topic == '/ublox/f9p/fix' else '/gps/rtk/fix'
                NS = M['sensor_msgs/msg/NavSatStatus']
                put(topic, 'sensor_msgs/msg/NavSatFix', ns, M['sensor_msgs/msg/NavSatFix'](
                    header=header(ns, 'gps_link'),
                    status=NS(status=m.status.status, service=m.status.service),
                    latitude=m.latitude, longitude=m.longitude, altitude=m.altitude,
                    position_covariance=np.asarray(m.position_covariance, dtype=np.float64),
                    position_covariance_type=m.position_covariance_type))
            print(f'{n_clouds} Mid360 clouds written to {out_bag}')


if __name__ == '__main__':
    main()
