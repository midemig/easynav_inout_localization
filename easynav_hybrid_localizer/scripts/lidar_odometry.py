#!/usr/bin/env python3
"""Light LiDAR odometry: scan-to-local-map VGICP (small_gicp), predicted at constant velocity.

It does not use the wheel odometry or the IMU, so that its errors are independent of theirs (a
separate corner for the Three-Cornered Hat of TchLocalizer). The scans are taken in the robot
frame (base_footprint), downsampled, registered against a local Gaussian voxel map that forgets
the voxels not seen for a while, and inserted into it.

As a node: subscribes to a PointCloud2 (`points`), publishes nav_msgs/Odometry on `odom_out`
(frame `odom_frame`, child `base_frame`, stamped as the scan; covariance from the registration's
Hessian). The sensor -> base_frame transform from /tf_static.

  ros2 run easynav_hybrid_localizer lidar_odometry.py --ros-args -p use_sim_time:=true \\
    -p points:=/points -p odom_out:=/lidar_odom

As a module: LightLidarOdometry(T_base_sensor).process(t, points) -> 4x4 pose of the robot.
"""

import numpy as np
import small_gicp


class LightLidarOdometry:

    def __init__(self, T_base_sensor=np.eye(4), voxel=0.3, map_voxel=1.0, min_range=1.0,
                 max_range=60.0, max_correspondence=1.0, threads=2, lru_horizon=50):
        self.T_bs = np.asarray(T_base_sensor, float)
        self.voxel, self.min_range, self.max_range = voxel, min_range, max_range
        self.max_corr, self.threads = max_correspondence, threads
        self.map = small_gicp.GaussianVoxelMap(map_voxel)
        self.map.set_lru(horizon=lru_horizon, clear_cycle=10)
        self.T = None          # map <- robot, last scan
        self.D = np.eye(4)     # motion of the last scan interval
        self.t = None

    def process(self, t, points):
        """points: N x 3 in the sensor frame. Returns (pose 4x4, inlier ratio, 6x6 Hessian)."""
        p = np.asarray(points, float)
        r = np.linalg.norm(p, axis=1)
        p = p[np.isfinite(r) & (r > self.min_range) & (r < self.max_range)]
        p = p @ self.T_bs[:3, :3].T + self.T_bs[:3, 3]
        src, _ = small_gicp.preprocess_points(p, downsampling_resolution=self.voxel,
                                              num_neighbors=10, num_threads=self.threads)
        H = np.zeros((6, 6))
        ratio = 1.0
        if self.T is None:
            T = np.eye(4)
        else:
            # Constant velocity, scaled to this interval
            dt_prev = getattr(self, 'dt_prev', 0.1)
            dt = max(t - self.t, 1e-3)
            D = self.D if abs(dt - dt_prev) < 0.3 * dt_prev else _scale(self.D, dt / dt_prev)
            res = small_gicp.align(self.map, src, self.T @ D, max_correspondence_distance=self.max_corr,
                                   num_threads=self.threads, max_iterations=20)
            T = res.T_target_source
            H = np.asarray(res.H)
            ratio = res.num_inliers / max(src.size(), 1)
            self.D = np.linalg.inv(self.T) @ T
            self.dt_prev = dt
        self.map.insert(src, T)
        self.T, self.t = T, t
        return T, ratio, H


def _scale(D, s):
    """Rigid motion D scaled by s (axis-angle and translation, first order)."""
    from scipy.spatial.transform import Rotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(D[:3, :3]).as_rotvec() * s).as_matrix()
    out[:3, 3] = D[:3, 3] * s
    return out


def cloud_xyz(msg):
    """x, y, z of a sensor_msgs/PointCloud2 (float32 fields) as an N x 3 array."""
    off = {f.name: f.offset for f in msg.fields}
    n = msg.width * msg.height
    a = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(n, msg.point_step)
    return np.stack([a[:, off[k]:off[k] + 4].copy().view('<f4')[:, 0] for k in 'xyz'], 1)


def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import PointCloud2
    from tf2_ros import Buffer, TransformListener

    class LidarOdometryNode(Node):

        def __init__(self):
            super().__init__('lidar_odometry')
            self.declare_parameter('points', '/points')
            self.declare_parameter('odom_out', '/lidar_odom')
            self.declare_parameter('odom_frame', 'lidar_odom')
            self.declare_parameter('base_frame', 'base_footprint')
            self.declare_parameter('voxel', 0.3)
            self.declare_parameter('threads', 2)
            g = lambda k: self.get_parameter(k).value  # noqa: E731
            self.base, self.frame = g('base_frame'), g('odom_frame')
            self.voxel, self.threads = g('voxel'), g('threads')
            self.tf = Buffer()
            TransformListener(self.tf, self)
            self.lo = None
            self.pub = self.create_publisher(Odometry, g('odom_out'), 10)
            self.create_subscription(PointCloud2, g('points'), self.on_cloud, 5)

        def on_cloud(self, msg):
            if self.lo is None:
                try:
                    tr = self.tf.lookup_transform(self.base, msg.header.frame_id, rclpy.time.Time())
                except Exception:
                    return
                T = np.eye(4)
                q = tr.transform.rotation
                T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                v = tr.transform.translation
                T[:3, 3] = [v.x, v.y, v.z]
                self.lo = LightLidarOdometry(T, voxel=self.voxel, threads=self.threads)
            t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            T, ratio, H = self.lo.process(t, cloud_xyz(msg))
            o = Odometry()
            o.header.stamp = msg.header.stamp
            o.header.frame_id = self.frame
            o.child_frame_id = self.base
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            o.pose.pose.orientation.x, o.pose.pose.orientation.y = q[0], q[1]
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = q[2], q[3]
            # Registration covariance (inverse Hessian; small_gicp orders rotation, translation)
            try:
                C = np.linalg.inv(H + 1e-6 * np.eye(6))
                idx = [3, 4, 5, 0, 1, 2]
                o.pose.covariance = list(C[np.ix_(idx, idx)].ravel())
            except np.linalg.LinAlgError:
                pass
            o.twist.covariance[0] = ratio      # inlier ratio, for diagnostics
            self.pub.publish(o)

    rclpy.init()
    rclpy.spin(LidarOdometryNode())


if __name__ == '__main__':
    main()
