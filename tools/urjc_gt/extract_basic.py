"""Extract odom, gps, imu from a bag into an npz file."""
import sys, math
import numpy as np
from bag_tools import read_topics, stamp_ns

db, out = sys.argv[1], sys.argv[2]
odom, gps, imu, gpsvel = [], [], [], []
for topic, t, m in read_topics(db, {'/robotnik_base_control/odom', '/gps/fix', '/imu/data', '/gps/fix_velocity'}):
    if topic == '/robotnik_base_control/odom':
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        odom.append((t, stamp_ns(m.header), m.pose.pose.position.x, m.pose.pose.position.y,
                     m.pose.pose.position.z, yaw, m.twist.twist.linear.x, m.twist.twist.angular.z))
    elif topic == '/gps/fix':
        gps.append((t, stamp_ns(m.header), m.status.status, m.latitude, m.longitude, m.altitude,
                    m.position_covariance[0], m.position_covariance[4], m.position_covariance[8]))
    elif topic == '/imu/data':
        q = m.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pitch = math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x))))
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        imu.append((t, stamp_ns(m.header), roll, pitch, yaw, m.angular_velocity.z,
                    m.orientation_covariance[8], m.linear_acceleration.x, m.linear_acceleration.z))
    else:
        gpsvel.append((t, stamp_ns(m.header), m.twist.twist.linear.x, m.twist.twist.linear.y,
                       m.twist.covariance[0]))
np.savez(out, odom=np.array(odom, dtype=float), gps=np.array(gps, dtype=float),
         imu=np.array(imu, dtype=float), gpsvel=np.array(gpsvel, dtype=float))
print('odom', len(odom), 'gps', len(gps), 'imu', len(imu), 'gpsvel', len(gpsvel))
