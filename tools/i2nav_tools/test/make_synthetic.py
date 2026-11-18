#!/usr/bin/env python3
"""Synthetic i2Nav-like sequence to test the tools: a ROS1 bag with the dataset's topics and
types, and its text files, from a known trajectory (a loop at 1 m/s) in a box-shaped room.

usage: make_synthetic.py <out_dir>   (writes <out_dir>/synth/synth.bag and text files)
"""

import math
import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

LIVOX = """
std_msgs/Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
CustomPoint[] points
"""
LIVOX_POINT = """
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""

GT_YAW = math.radians(12.0)     # local NED -> map (what the georeference must recover)
LAT0, LON0, ALT0 = 30.5285, 114.3570, 25.0
WEEK = 2350


def main():
    out = Path(sys.argv[1]) / 'synth'
    out.mkdir(parents=True, exist_ok=True)
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg(LIVOX, 'livox_ros_driver/msg/CustomMsg'))
    ts.register(get_types_from_msg(LIVOX_POINT, 'livox_ros_driver/msg/CustomPoint'))
    M = ts.types

    import pyproj
    tr = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:32650', always_xy=True)
    inv = pyproj.Transformer.from_crs('EPSG:32650', 'EPSG:4326', always_xy=True)
    e0, n0 = tr.transform(LON0, LAT0)

    dur, r = 60.0, 8.0
    t0_unix = WEEK * 604800 + 315964800 - 18 + 200000.0  # SOW 200000
    sow0 = 200000.0

    def pose(t):  # NED position of the IMU and heading; a circle at 1 m/s
        a = t / r
        n, e = r * math.sin(a), r - r * math.cos(a)
        return np.array([n, e, -0.852]), a  # heading = a (from north, towards east)

    # Ground truth (200 Hz)
    tt = np.arange(0, dur, 0.005)
    with open(out / 'synth_trajectory.csv', 'w') as f:
        for t in tt:
            p, h = pose(t)
            q = (0.0, 0.0, math.sin(h / 2), math.cos(h / 2))  # FRD body in NED: yaw only
            f.write(f'{sow0 + t:.4f} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} '
                    f'{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n')
    with open(out / 'synth_ODO_SPEED.txt', 'w') as f:
        for t in np.arange(0, dur, 0.02):
            f.write(f'{sow0 + t:.6f} 1.000000\n')

    def antenna_geo(t):
        p, h = pose(t)
        R = np.array([[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1]])
        a = p + R @ np.array([0.0, -0.07, -0.365])
        enu = np.array([a[1], a[0], -a[2]])
        c, s = math.cos(GT_YAW), math.sin(GT_YAW)
        m = np.array([c * enu[0] - s * enu[1], s * enu[0] + c * enu[1], enu[2]])
        lon, lat = inv.transform(e0 + m[0], n0 + m[1])
        return lat, lon, ALT0 + m[2]

    with open(out / 'synth_OEM7_GNSS.pos', 'w') as f:
        for t in np.arange(1, dur - 1, 1.0):
            lat, lon, alt = antenna_geo(t)
            f.write(f'{sow0 + t:.3f} {lat:.9f} {lon:.9f} {alt:.4f} 0.010 0.010 0.020\n')

    # Room: walls at +-15 m (local NED box) and a ceiling, seen by the Mid360
    rng = np.random.default_rng(0)
    with Writer(out / 'synth.bag') as w:
        def conn(topic, typ):
            return w.add_connection(topic, typ, typestore=ts)
        c_imu = conn('/adi/adis16465/imu', 'sensor_msgs/msg/Imu')
        c_fix = conn('/ublox/f9p/fix', 'sensor_msgs/msg/NavSatFix')
        c_rtk = conn('/novatel/oem7/fix', 'sensor_msgs/msg/NavSatFix')
        c_mid = conn('/livox/mid360/points', 'livox_ros_driver/msg/CustomMsg')
        msgs = []
        H = M['std_msgs/msg/Header']
        T = M['builtin_interfaces/msg/Time']

        def hdr(t, frame):
            u = t0_unix + t
            return H(seq=0, stamp=T(sec=int(u), nanosec=int((u % 1) * 1e9)), frame_id=frame)
        V3 = M['geometry_msgs/msg/Vector3']
        Q = M['geometry_msgs/msg/Quaternion']
        for t in np.arange(0, dur, 0.005):
            # FRD gyro: turning right (heading increases) is +z down; ROS1 driver gives FRD
            m = M['sensor_msgs/msg/Imu'](
                header=hdr(t, 'adis16465'), orientation=Q(x=0, y=0, z=0, w=1),
                orientation_covariance=np.zeros(9),
                angular_velocity=V3(x=0.0, y=0.0, z=1.0 / r),
                angular_velocity_covariance=np.zeros(9),
                linear_acceleration=V3(x=0.0, y=1.0 / r, z=-9.81),
                linear_acceleration_covariance=np.zeros(9))
            msgs.append((t, c_imu, m, 'sensor_msgs/msg/Imu'))
        NS = M['sensor_msgs/msg/NavSatStatus']
        for t in np.arange(1, dur - 1, 1.0):
            lat, lon, alt = antenna_geo(t)
            for c, noise in ((c_fix, 1.5), (c_rtk, 0.01)):
                m = M['sensor_msgs/msg/NavSatFix'](
                    header=hdr(t, 'f9p'), status=NS(status=0, service=1),
                    latitude=lat + rng.normal(0, noise) / 111000, longitude=lon,
                    altitude=alt, position_covariance=np.diag([noise ** 2] * 3).flatten(),
                    position_covariance_type=2)
                msgs.append((t, c, m, 'sensor_msgs/msg/NavSatFix'))
        P = M['livox_ros_driver/msg/CustomPoint']
        for t in np.arange(0, dur, 0.1):
            p, h = pose(t)
            n = 2000
            az = rng.uniform(-math.pi, math.pi, n)
            el = rng.uniform(math.radians(-7), math.radians(52), n)
            d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
            # lidar FLU at heading h; world NED box: distances to walls |n|,|e| <= 15, ceiling
            Rw = np.array([[math.cos(h), math.sin(h), 0], [math.sin(h), -math.cos(h), 0],
                           [0, 0, -1]])  # FLU lidar -> NED
            dw = d @ Rw.T
            o = p + np.array([0, 0, -0.159])
            ts_ = []
            for k, lim in ((0, 15.0), (1, 15.0)):
                with np.errstate(divide='ignore'):
                    ts_.append(np.where(dw[:, k] > 0, (lim - o[k]) / dw[:, k],
                                        (-lim - o[k]) / dw[:, k]))
            with np.errstate(divide='ignore'):
                # ceiling 4 m above the floor (NED z = 0)
                ts_.append(np.where(dw[:, 2] < 0, (-4.0 - o[2]) / dw[:, 2], (0.0 - o[2]) / dw[:, 2]))
            rr = np.min(np.stack(ts_, 1), 1)
            pts = d * rr[:, None]
            plist = [P(offset_time=int(i * 1e8 / n), x=float(q[0]), y=float(q[1]), z=float(q[2]),
                       reflectivity=100, tag=0, line=0) for i, q in enumerate(pts)]
            hd = hdr(t, 'mid360')
            m = M['livox_ros_driver/msg/CustomMsg'](
                header=hd, timebase=int((t0_unix + t) * 1e9), point_num=n, lidar_id=0,
                rsvd=np.zeros(3, dtype=np.uint8), points=plist)
            msgs.append((t, c_mid, m, 'livox_ros_driver/msg/CustomMsg'))
        msgs.sort(key=lambda x: x[0])
        for t, c, m, typ in msgs:
            w.write(c, int((t0_unix + t) * 1e9), ts.serialize_ros1(m, typ))
    print(f'written {out}: GT yaw {math.degrees(GT_YAW)} deg')


if __name__ == '__main__':
    main()
