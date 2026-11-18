#!/usr/bin/env python3
"""Converts a ROS1 bag into a ROS2 bag (sqlite3) with a subset of its topics, renamed to the
names the EasyNav configurations use, plus the static transforms of the dataset's calibration.
Message types are kept (custom ones, e.g. ublox_msgs, too: their definitions come from the bag),
so raw GNSS topics survive; replaying those needs their message packages.

The profile (YAML) of a dataset:
  topics:            # source topic -> output topic (and, optionally, a new frame_id)
    /velodyne_points: {out: /points, frame: velodyne}
    /ublox/navsat:    {out: /ublox/navsat}
  imu_to_flu: [/imu/data]   # optional: IMU topics given in FRD, turned to FLU
  static_tf:         # parent -> child as a 4x4 (or 3x4) matrix, rows
    - {parent: base_link, child: velodyne, matrix: [[...], [...], [...]]}

usage: ros1_to_ros2_subset.py --profile <profile.yaml> --bag <in.bag> --out <out_dir>
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability
from rosbags.interfaces import QosTime
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from i2nav_common import R_to_quat_xyzw


def qos(latched):
    zero = QosTime(sec=0, nsec=0)
    return [Qos(history=QosHistory.KEEP_LAST, depth=1 if latched else 10,
                reliability=QosReliability.RELIABLE,
                durability=QosDurability.TRANSIENT_LOCAL if latched else QosDurability.VOLATILE,
                deadline=zero, lifespan=zero, liveliness=QosLiveliness.AUTOMATIC,
                liveliness_lease_duration=zero, avoid_ros_namespace_conventions=False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True, type=Path)
    ap.add_argument('--bag', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    prof = yaml.safe_load(open(args.profile))
    topics = prof['topics']
    flu = set(prof.get('imu_to_flu', []))

    ts2 = get_typestore(Stores.ROS2_LYRICAL)
    with AnyReader([args.bag]) as reader:
        # The bag's own types (custom ones too) for the output
        ts2.register({k: v for k, v in reader.typestore.fielddefs.items()
                      if k not in ts2.fielddefs})
        conns = [c for c in reader.connections if c.topic in topics]
        missing = set(topics) - {c.topic for c in conns}
        if missing:
            print(f'not in the bag: {sorted(missing)}')
        with Writer(args.out, version=9) as w:
            out_conn = {}
            for c in conns:
                o = topics[c.topic]['out']
                if o not in out_conn:
                    out_conn[o] = w.add_connection(o, c.msgtype, typestore=ts2,
                                                   offered_qos_profiles=qos(False))
            M = ts2.types
            tfs = []
            for s in prof.get('static_tf', []):
                T = np.eye(4)
                m = np.array(s['matrix'], dtype=float)
                T[:m.shape[0], :m.shape[1]] = m
                q = R_to_quat_xyzw(T[:3, :3])
                t0 = reader.start_time
                tfs.append(M['geometry_msgs/msg/TransformStamped'](
                    header=M['std_msgs/msg/Header'](
                        stamp=M['builtin_interfaces/msg/Time'](sec=t0 // 10**9,
                                                               nanosec=t0 % 10**9),
                        frame_id=s['parent']),
                    child_frame_id=s['child'],
                    transform=M['geometry_msgs/msg/Transform'](
                        translation=M['geometry_msgs/msg/Vector3'](x=T[0, 3], y=T[1, 3],
                                                                   z=T[2, 3]),
                        rotation=M['geometry_msgs/msg/Quaternion'](x=q[0], y=q[1], z=q[2],
                                                                   w=q[3]))))
            if tfs:
                cs = w.add_connection('/tf_static', 'tf2_msgs/msg/TFMessage', typestore=ts2,
                                      offered_qos_profiles=qos(True))
                w.write(cs, reader.start_time, ts2.serialize_cdr(
                    M['tf2_msgs/msg/TFMessage'](transforms=tfs), 'tf2_msgs/msg/TFMessage'))
            n = {}
            for c, t, data in reader.messages(connections=conns):
                m = reader.deserialize(data, c.msgtype)
                spec = topics[c.topic]
                if 'frame' in spec and hasattr(m, 'header'):
                    m.header.frame_id = spec['frame']
                if c.topic in flu:
                    for v in (m.angular_velocity, m.linear_acceleration):
                        v.y, v.z = -v.y, -v.z
                # Stamp: the message's own when it has one (the sensors' clock), else the bag's
                ns = t
                if hasattr(m, 'header') and (m.header.stamp.sec or m.header.stamp.nanosec):
                    ns = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
                w.write(out_conn[spec['out']], ns, ts2.serialize_cdr(m, c.msgtype))
                n[spec['out']] = n.get(spec['out'], 0) + 1
    for k, v in sorted(n.items()):
        print(f'  {k:30s} {v}')


if __name__ == '__main__':
    main()
