#!/usr/bin/env python3
"""Degrades a robot's inputs on the fly, between a bag and EasyNav, for ablations (nothing is recorded again):

- IMU (imu.in -> imu.out): a gyro bias, constant (imu.gyro_bias_deg_min) plus a random walk
  (imu.bias_walk_deg_min, per sqrt(minute)), on the turn rate and, integrated, on the orientation's yaw.
- Wheel odometry, on the TF odom -> base_footprint (tf.in -> tf.out; the other transforms pass) and on the
  topic (odom.in -> odom.out), both from one model: odom.scale (distance), odom.yaw_scale (turns),
  odom.yaw_drift_deg_m (heading drift per metre), odom.noise_xy (m per sqrt(m)), odom.noise_yaw_deg (deg per
  sqrt(m)); the topic's covariances: odom.covariance keep | zero | scale, with odom.covariance_scale.
- GNSS (gnss.in -> gnss.out): gnss.sigma_scale multiplies the reported deviations (< 1 optimistic, > 1
  pessimistic); gnss.covariance keep | unknown (no covariance at all).

All of it is deterministic for a seed. With the defaults everything passes unchanged.

    ros2 bag play <bag> --remap /tf:=/tf_raw ...
    python3 degrade_inputs.py --ros-args -p imu.gyro_bias_deg_min:=-3.0 -p gnss.sigma_scale:=0.3
"""
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, NavSatFix
from tf2_msgs.msg import TFMessage


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def quat_mul(a, b):
    return (a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])


def turn(q, angle):
    """q rotated by angle about the world's z."""
    x, y, z, w = quat_mul((0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)), (q.x, q.y, q.z, q.w))
    q.x, q.y, q.z, q.w = x, y, z, w


class OdomModel:
    """degraded planar odometry from the raw one, shared by the TF and the topic."""

    def __init__(self, p, rng):
        self.p, self.rng = p, rng
        self.t = None
        self.raw = self.deg = None          # (x, y, yaw) at the newest stamp seen

    def apply(self, t, x, y, yaw):
        if self.raw is None:
            self.t, self.raw, self.deg = t, (x, y, yaw), (x, y, yaw)
        rx, ry, ryaw = self.raw
        c, s = math.cos(ryaw), math.sin(ryaw)
        dx, dy = c * (x - rx) + s * (y - ry), -s * (x - rx) + c * (y - ry)
        dyaw = math.remainder(yaw - ryaw, 2 * math.pi)
        if t > self.t:                      # a new step: degrade it and keep it
            p, d = self.p, math.hypot(dx, dy)
            dx, dy = dx * p['scale'], dy * p['scale']
            dyaw = dyaw * p['yaw_scale'] + math.radians(p['yaw_drift_deg_m']) * d
            if d > 0:
                dx += self.rng.normal(0, p['noise_xy'] * math.sqrt(d))
                dy += self.rng.normal(0, p['noise_xy'] * math.sqrt(d))
                dyaw += math.radians(self.rng.normal(0, p['noise_yaw_deg'] * math.sqrt(d)))
        gx, gy, gyaw = self.deg
        c, s = math.cos(gyaw), math.sin(gyaw)
        out = (gx + c * dx - s * dy, gy + s * dx + c * dy, gyaw + dyaw)
        if t > self.t:
            self.t, self.raw, self.deg = t, (x, y, yaw), out
        return out


class Degrader(Node):
    def __init__(self):
        super().__init__('degrade_inputs')
        d = self.declare_parameter
        self.rng = np.random.default_rng(d('seed', 0).value)
        self.bias = math.radians(d('imu.gyro_bias_deg_min', 0.0).value) / 60.0
        self.walk = math.radians(d('imu.bias_walk_deg_min', 0.0).value) / 60.0
        self.odo = OdomModel({k: d('odom.' + k, v).value for k, v in (
            ('scale', 1.0), ('yaw_scale', 1.0), ('yaw_drift_deg_m', 0.0), ('noise_xy', 0.0), ('noise_yaw_deg', 0.0))},
            self.rng)
        self.odom_cov = d('odom.covariance', 'keep').value
        self.odom_cov_scale = d('odom.covariance_scale', 1.0).value
        self.sigma_scale = d('gnss.sigma_scale', 1.0).value
        self.gnss_cov = d('gnss.covariance', 'keep').value
        self.odom_frame = d('tf.odom_frame', 'odom').value
        self.base_frame = d('tf.base_frame', 'base_footprint').value
        self.imu_t, self.drift = None, 0.0
        qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE)
        best = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.imu_pub = self.create_publisher(Imu, d('imu.out', '/imu/data_degraded').value, 100)
        self.odom_pub = self.create_publisher(Odometry, d('odom.out', '/odom_degraded').value, 100)
        self.gnss_pub = self.create_publisher(NavSatFix, d('gnss.out', '/gps/fix_degraded').value, 10)
        self.tf_pub = self.create_publisher(TFMessage, d('tf.out', '/tf').value, qos)
        self.create_subscription(Imu, d('imu.in', '/imu/data').value, self.on_imu, best)
        self.create_subscription(Odometry, d('odom.in', '/robotnik_base_control/odom').value, self.on_odom, best)
        self.create_subscription(NavSatFix, d('gnss.in', '/gps/fix').value, self.on_gnss, best)
        self.create_subscription(TFMessage, d('tf.in', '/tf_raw').value, self.on_tf, qos)

    def on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.imu_t is not None and t > self.imu_t:
            dt = t - self.imu_t
            self.bias += self.rng.normal(0, self.walk * math.sqrt(dt / 60.0)) if self.walk > 0 else 0.0
            self.drift += self.bias * dt
        self.imu_t = t
        m.angular_velocity.z += self.bias
        turn(m.orientation, self.drift)
        self.imu_pub.publish(m)

    def pose2d(self, stamp, pos, q):
        t = stamp.sec + stamp.nanosec * 1e-9
        yaw = yaw_of(q)
        x, y, gyaw = self.odo.apply(t, pos.x, pos.y, yaw)
        pos.x, pos.y = x, y
        turn(q, gyaw - yaw)

    def on_odom(self, m):
        self.pose2d(m.header.stamp, m.pose.pose.position, m.pose.pose.orientation)
        for c in (m.pose.covariance, m.twist.covariance):
            if self.odom_cov == 'zero':
                c[:] = 0.0
            elif self.odom_cov == 'scale':
                c *= self.odom_cov_scale
        self.odom_pub.publish(m)

    def on_tf(self, m):
        for t in m.transforms:
            if t.header.frame_id.lstrip('/') == self.odom_frame and t.child_frame_id.lstrip('/') == self.base_frame:
                self.pose2d(t.header.stamp, t.transform.translation, t.transform.rotation)
        self.tf_pub.publish(m)

    def on_gnss(self, m):
        if self.gnss_cov == 'unknown':
            m.position_covariance[:] = 0.0
            m.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        else:
            m.position_covariance *= self.sigma_scale ** 2
        self.gnss_pub.publish(m)


def main():
    rclpy.init()
    node = Degrader()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):          # interrupted at the end of a run
        pass


if __name__ == '__main__':
    main()
