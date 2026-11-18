"""Shared helpers for the i2Nav-Robot sequences: calibration, frames, time and georeferencing.

Frames (all FLU, as in ROS):
- base_footprint: Ranger chassis centre on the floor (odo_lever of the calibration).
- imu_link: ADIS16465 (the ground truth's reference point), axes as the chassis.
- mid360 / at128: the LiDARs, from their LiDAR-IMU extrinsics.
- gps_link: the GNSS antenna (gnss_lever), shared by the F9P and the OEM719.

The calibration gives everything in the ADIS16465 front-right-down frame: F = diag(1, -1, -1)
takes it to FLU.
"""

import math

import numpy as np
import yaml

GPS_LEAP_SECOND = 18
F = np.diag([1.0, -1.0, -1.0])  # FRD <-> FLU


def gps_to_unix(week, sow):
    return sow + week * 604800 + 315964800 - GPS_LEAP_SECOND


def unix_to_gps(seconds):
    second_gps = seconds + GPS_LEAP_SECOND - 315964800
    week = math.floor(second_gps / 604800)
    return week, second_gps - week * 604800


def T_from(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat_xyzw(R):
    """Rotation matrix (or stack of them) to quaternions (x, y, z, w), w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    single = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = np.empty((len(R), 4))
    for k in range(len(R)):
        m = R[k]
        if tr[k] > 0:
            s = math.sqrt(tr[k] + 1.0) * 2
            q[k] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s,
                    0.25 * s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q[k] = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s,
                    (m[2, 1] - m[1, 2]) / s]
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q[k] = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s,
                    (m[0, 2] - m[2, 0]) / s]
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q[k] = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s,
                    (m[1, 0] - m[0, 1]) / s]
    q[q[:, 3] < 0] *= -1
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q[0] if single else q


def rpy_to_quat_xyzw(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


class Calibration:
    """Static transforms base_footprint -> sensor (4x4, FLU) from the dataset's calibration."""

    def __init__(self, path):
        with open(path) as f:
            c = yaml.safe_load(f)
        adis = c['adis16465']
        # Floor below the IMU: odo_lever is the chassis centre in the IMU's FRD frame
        self.imu_height = float(adis['odo_lever'][2])
        self.T_bf_imu = T_from(np.eye(3), [0.0, 0.0, self.imu_height])
        self.T_bf_gps = self.T_bf_imu @ T_from(np.eye(3), F @ np.array(adis['gnss_lever']))
        self.gnss_lever_frd = np.array(adis['gnss_lever'], dtype=float)
        self.odo_lever_frd = np.array(adis['odo_lever'], dtype=float)
        self.T_bf_lidar = {}
        for name in ('mid360', 'at128'):
            T = np.array(c['lidar'][name]['T_lidar_imu'], dtype=float)  # Pi = R * Pl + t, IMU in FRD
            self.T_bf_lidar[name] = self.T_bf_imu @ T_from(F @ T[:3, :3], F @ T[:3, 3])

    def static_transforms(self):
        # base_link: EasyNav's default robot frame, at the footprint
        out = {'base_link': np.eye(4), 'imu_link': self.T_bf_imu, 'gps_link': self.T_bf_gps}
        out.update(self.T_bf_lidar)
        return out


def load_pos(path):
    """*_GNSS.pos: t (SOW), lat, lon, alt, std (lat, lon, alt). Skips comments."""
    rows = []
    with open(path) as f:
        for line in f:
            s = line.split()
            if not s or not s[0][0].isdigit():
                continue
            rows.append([float(v) for v in s[:7]])
    return np.array(rows)


def load_trajectory(path):
    """*_trajectory.csv (TUM): t (SOW), position (local NED), quaternion (x, y, z, w) of the
    ADIS16465 (FRD) in the local NED frame."""
    rows = []
    with open(path) as f:
        for line in f:
            s = line.replace(',', ' ').split()
            if not s or not s[0][0].isdigit():
                continue
            rows.append([float(v) for v in s[:8]])
    a = np.array(rows)
    # Strictly increasing times (a few files repeat a stamp): the first of each is kept
    a = a[np.argsort(a[:, 0], kind='stable')]
    return a[np.r_[True, np.diff(a[:, 0]) > 0]]


class MapFrame:
    """The localizers' map frame: UTM-aligned, origin at (lat0, lon0, alt0), as FusionLocalizer
    builds it (UTM easting/northing minus the origin's, altitude minus alt0)."""

    def __init__(self, lat0, lon0, alt0):
        import pyproj
        self.lat0, self.lon0, self.alt0 = lat0, lon0, alt0
        zone = int((lon0 + 180) // 6) + 1
        epsg = (32600 if lat0 >= 0 else 32700) + zone
        self.tr = pyproj.Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True)
        self.inv = pyproj.Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True)
        self.e0, self.n0 = self.tr.transform(lon0, lat0)

    def from_geo(self, lat, lon, alt):
        e, n = self.tr.transform(np.asarray(lon), np.asarray(lat))
        return np.stack([e - self.e0, n - self.n0, np.asarray(alt) - self.alt0], axis=-1)

    def to_geo(self, xyz):
        lon, lat = self.inv.transform(xyz[..., 0] + self.e0, xyz[..., 1] + self.n0)
        return lat, lon, xyz[..., 2] + self.alt0
