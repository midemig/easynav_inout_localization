"""Offline prototypes for the architecture study: scan-to-map registration, a black-box map localizer, and the
fusion schemes (loose: an arbiter of localizers; tight: one filter with the registration inside)."""
import numpy as np

from benchlib import LEVER, rot, wrap

CHI2_2, CHI2_3 = 9.21, 11.34


# ---------------------------------------------------------------- registration
def register(m, pts, pose, iters=12, sigma=0.10, d_in=0.6):
    """scan-to-map on the distance field from pose. Returns pose, information (3x3), overlap."""
    x = np.array(pose, float)
    n = len(pts)
    if n < 30:
        return x, np.zeros((3, 3)), 0.0
    for it in range(iters):
        c, s = np.cos(x[2]), np.sin(x[2])
        w = pts @ np.array([[c, s], [-s, c]]) + x[:2]
        d, g = m.lookup(w)
        inl = d < (d_in * 2 if it < 3 else d_in)
        if inl.sum() < 20:
            return x, np.zeros((3, 3)), inl.sum() / n
        dr = np.stack([-s * pts[:, 0] - c * pts[:, 1], c * pts[:, 0] - s * pts[:, 1]], 1)
        J = np.column_stack([g, np.einsum('ij,ij->i', g, dr)])[inl]
        r = d[inl]
        wt = np.minimum(1.0, 0.15 / np.maximum(r, 1e-6))
        H = (J * wt[:, None]).T @ J
        b = (J * wt[:, None]).T @ r
        dx = -np.linalg.solve(H + 1e-3 * np.eye(3) * (1 + np.trace(H)) * 1e-3 + 1e-6 * np.eye(3), b)
        x += dx
        if np.hypot(dx[0], dx[1]) < 1e-3 and abs(dx[2]) < 1e-4 and it >= 3:
            break
    c, s = np.cos(x[2]), np.sin(x[2])
    w = pts @ np.array([[c, s], [-s, c]]) + x[:2]
    d, g = m.lookup(w)
    inl = d < d_in
    dr = np.stack([-s * pts[:, 0] - c * pts[:, 1], c * pts[:, 0] - s * pts[:, 1]], 1)
    J = np.column_stack([g, np.einsum('ij,ij->i', g, dr)])[inl]
    return x, J.T @ J / sigma ** 2, inl.sum() / n


def score(m, pts, pose, d_in=0.6):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d, _ = m.lookup(pts @ np.array([[c, s], [-s, c]]) + pose[:2])
    return np.mean(np.exp(-0.5 * (np.minimum(d, d_in) / 0.2) ** 2))


def search(m, pts, pose, cov, step=0.75, max_starts=150):
    """multi-start registration within 2.5 sigma of pose: the best scoring one."""
    sx = np.sqrt(max(cov[0, 0], cov[1, 1]))
    r = min(2.5 * sx, 8.0)
    syaw = min(2.5 * np.sqrt(cov[2, 2]), 0.6)
    offs = np.arange(-r, r + 1e-6, max(step, 2 * r / 9)) if r > step else np.array([0.0])
    yaws = np.arange(-syaw, syaw + 1e-6, 0.12) if syaw > 0.08 else np.array([0.0])
    starts = [(dx, dy, dy_) for dx in offs for dy in offs for dy_ in yaws if dx * dx + dy * dy <= r * r + 1e-6]
    if len(starts) > max_starts:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_starts).astype(int)]
    sub = pts[::2]
    sc = np.array([score(m, sub, pose + np.array(s)) for s in starts])
    best = None
    for k in np.argsort(-sc)[:5]:
        x, H, o = register(m, pts, pose + np.array(starts[k]))
        q = score(m, pts, x)
        if best is None or q > best[3]:
            best = (x, H, o, q)
    return best[:3]


def reg_cov(H, overlap, d_max=0.5, floor=(0.03, 0.005)):
    """covariance of a registration: its information, bounded by what the map does not explain
    (the unexplained share of the scan may pull it up to d_max: d_max (1 - o) / o)."""
    R = np.linalg.inv(H + 1e-9 * np.eye(3))
    bound = d_max * (1 - overlap) / max(overlap, 1e-3)
    R += np.diag([floor[0] ** 2 + bound ** 2, floor[0] ** 2 + bound ** 2, floor[1] ** 2 + (bound / 5.0) ** 2])
    return R


# ---------------------------------------------------------------- odometry
class DeadReckoning:
    """wheel distance + gyro heading (optionally with an injected gyro bias, rad/s)."""

    def __init__(self, seq, gyro_bias=0.0, heading='imu'):
        o, im = seq.odom, seq.imu
        self.t = o[:, 0]
        dt = np.diff(self.t, prepend=self.t[0])
        if heading == 'imu':
            ti = im[:, 0]
            yaw_i = np.concatenate([[0], np.cumsum((im[:-1, 1] + gyro_bias) * np.diff(ti))])
            yaw = np.interp(self.t, ti, yaw_i)
        else:
            yaw = np.unwrap(o[:, 3])
        v = o[:, 4]
        self.x = np.cumsum(v * np.cos(yaw) * dt)
        self.y = np.cumsum(v * np.sin(yaw) * dt)
        self.yaw = yaw
        self.dist = np.cumsum(np.abs(v) * dt)
        self.turn = np.cumsum(np.abs(np.diff(yaw, prepend=yaw[0])))

    def at(self, t):
        return np.array([np.interp(t, self.t, self.x), np.interp(t, self.t, self.y), np.interp(t, self.t, self.yaw),
                         np.interp(t, self.t, self.dist), np.interp(t, self.t, self.turn)])

    def delta(self, a, b):
        """(dx, dy) in the robot frame at a, dyaw, distance, turn, dt."""
        pa, pb = self.at(a), self.at(b)
        d = rot(pa[2]).T @ (pb[:2] - pa[:2])
        return d, pb[2] - pa[2], pb[3] - pa[3], pb[4] - pa[4], b - a


ODO = dict(long_var=4e-4, lat_var=1e-4, rot_var=1e-4, drift_var=1e-6)


class PoseFilter:
    """EKF: planar pose (+ gyro bias) + extra states appended by the users."""

    def __init__(self, pose, cov, extra=0, gyro_bias=True, odo=ODO):
        self.nb = 4 if gyro_bias else 3
        self.x = np.zeros(self.nb + extra)
        self.x[:3] = pose
        self.P = np.zeros((len(self.x),) * 2)
        self.P[:3, :3] = cov
        if gyro_bias:
            self.P[3, 3] = np.radians(5.0 / 60) ** 2          # 5 deg/min
        self.odo = odo

    def predict(self, delta, Qextra=None, Fextra=None):
        d, dyaw, dist, turn, dt = delta
        n = len(self.x)
        c, s = np.cos(self.x[2]), np.sin(self.x[2])
        F = np.eye(n)
        F[0, 2] = -s * d[0] - c * d[1]
        F[1, 2] = c * d[0] - s * d[1]
        if self.nb == 4:
            F[2, 3] = -dt
            dyaw = dyaw - self.x[3] * dt
        self.x[0] += c * d[0] - s * d[1]
        self.x[1] += s * d[0] + c * d[1]
        self.x[2] += dyaw
        o = self.odo
        Qb = np.diag([o['long_var'] * dist + 1e-8, o['lat_var'] * dist + 1e-8])
        Rm = np.array([[c, -s], [s, c]])
        Q = np.zeros((n, n))
        Q[:2, :2] = Rm @ Qb @ Rm.T
        Q[2, 2] = o['rot_var'] * turn + o['drift_var'] * dt
        if self.nb == 4:
            Q[3, 3] = (np.radians(1.0 / 60) ** 2) * dt / 60.0      # 1 deg/min per sqrt(min)
        if Fextra is not None:
            F[self.nb:, self.nb:] = Fextra
            Q[self.nb:, self.nb:] = Qextra
            self.x[self.nb:] = Fextra @ self.x[self.nb:]
        self.P = F @ self.P @ F.T + Q

    def innovation(self, nu, H, R):
        S = H @ self.P @ H.T + R
        return float(nu @ np.linalg.solve(S, nu)), S

    def update(self, nu, H, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x += K @ nu
        self.x[2] = wrap(self.x[2])
        I = np.eye(len(self.x))
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T


def robust_update(f, nu, H, R, gate):
    """update with the covariance inflated to keep the innovation inside the gate (soft rejection)."""
    nis, _ = f.innovation(nu, H, R)
    if nis > gate:
        R = R * (nis / gate) ** 2
    f.update(nu, H, R)
    return nis


# ---------------------------------------------------------------- a black-box map localizer
class MapLocalizer:
    """A stand-alone map localizer (odometry + scan registration), as a plugin would be: it outputs pose,
    covariance and quality (the share of its scan the map explains) and takes resets. honest=False reports
    what a particle filter typically does: a small covariance whatever the map explains."""

    def __init__(self, m, pose, cov, honest=True, min_overlap=0.2):
        self.m, self.honest, self.min_overlap = m, honest, min_overlap
        self.f = PoseFilter(pose, cov, gyro_bias=False)
        self.quality = 0.0

    def reset(self, pose, cov, pts):
        x, H, o = search(self.m, pts, pose, cov)
        if o >= 0.5:                      # a relocalization is believed only if the map explains the scan
            self.f.x[:3] = x
            self.f.P[:3, :3] = reg_cov(H, o) + np.diag([0.05, 0.05, 0.01]) ** 2
            self.quality = o
            return True
        self.f.x[:3] = pose
        self.f.P[:3, :3] = cov
        return False

    def step(self, delta, pts):
        self.f.predict(delta)
        x, H, o = register(self.m, pts, self.f.x[:3])
        self.quality = o
        if o >= self.min_overlap and np.linalg.eigvalsh(H)[0] > 1.0:
            nu = x - self.f.x[:3]
            nu[2] = wrap(nu[2])
            R = reg_cov(H, o) if self.honest else reg_cov(H, 1.0)
            robust_update(self.f, nu, np.eye(3), R, CHI2_3)

    def output(self):
        if not self.honest:
            return self.f.x[:3].copy(), np.diag([0.1, 0.1, 0.03]) ** 2, self.quality
        return self.f.x[:3].copy(), self.f.P[:3, :3].copy(), self.quality
