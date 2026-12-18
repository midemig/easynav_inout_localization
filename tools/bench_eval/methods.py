"""The fusion schemes compared, on one sequence. Each returns rows (t, x, y, yaw, sigma_xy, extras...)."""
import numpy as np

from benchlib import LEVER, rot, wrap
from core import CHI2_2, CHI2_3, DeadReckoning, MapLocalizer, PoseFilter, reg_cov, register, robust_update, search


def events(seq, scan_every=2):
    ev = [(t, 0, i) for i, t in list(enumerate(seq.scan_t))[::scan_every]]
    ev += [(g[0], 1, i) for i, g in enumerate(seq.gps) if g[6] >= 0 and np.isfinite(g[1])]
    ev.sort()
    return ev


def start(seq, t0, rng):
    g = seq.gt_at(np.array([t0]))[0]
    return g + np.array([rng.normal(0, 0.15), rng.normal(0, 0.15), rng.normal(0, 0.03)]), np.diag([0.3, 0.3, 0.06]) ** 2


class GnssOffset:
    """A position source with an offset state (Gauss-Markov, 2 states at index i of the filter). With adapt,
    the offset's process noise follows what the source moves beyond the odometry between fixes (its offset
    is not stationary then: multipath, a receiver converging), whatever deviation it reports."""

    def __init__(self, i, sigma=2.0, tau=120.0, k=1.0, floor=0.3, offset=True, adapt=False, e0=0.1, alpha=0.2, corr=1.0):
        self.corr = corr
        self.i, self.sigma, self.tau, self.k, self.floor, self.offset = i, sigma, tau, k, floor, offset
        self.adapt, self.e0, self.alpha = adapt, e0, alpha
        self.prev, self.e, self.q_extra = None, 0.0, 0.0

    def init(self, f):
        if self.offset:
            f.P[self.i:self.i + 2, self.i:self.i + 2] = np.eye(2) * self.sigma ** 2

    def dynamics(self, dt):
        if not self.offset:
            return np.eye(2), np.zeros((2, 2))
        if self.tau <= 0:                 # a constant offset (slow random walk, 1e-5 m^2/s)
            return np.eye(2), np.eye(2) * 1e-5 * dt
        a = np.exp(-dt / self.tau)
        return np.eye(2) * a, np.eye(2) * self.sigma ** 2 * (1 - a * a)

    def update(self, f, g, dr_pose=None):
        yaw = f.x[2]
        c, s = np.cos(yaw), np.sin(yaw)
        lev = np.array([c * LEVER[0] - s * LEVER[1], s * LEVER[0] + c * LEVER[1]])
        extra = 0.0
        if self.adapt and dr_pose is not None:
            ant = dr_pose[:2] + rot(dr_pose[2]) @ LEVER
            if self.prev is not None and g[0] - self.prev[0] < 2.5:
                d = (g[1:3] - self.prev[1]) - rot(yaw - dr_pose[2]) @ (ant - self.prev[2])
                self.e += self.alpha * (min(d @ d / 2, 25.0) - self.e)
            self.prev = (g[0], g[1:3].copy(), ant)
            extra = max(self.e - self.e0 ** 2, 0.0)
            if self.offset:
                f.P[self.i:self.i + 2, self.i:self.i + 2] += np.eye(2) * extra
        H = np.zeros((2, len(f.x)))
        H[:, :2] = np.eye(2)
        H[:, 2] = [-lev[1], lev[0]]
        pred = f.x[:2] + lev
        if self.offset:
            H[:, self.i:self.i + 2] = np.eye(2)
            pred = pred + f.x[self.i:self.i + 2]
        R = (np.array([[g[3], g[5]], [g[5], g[4]]]) * self.k ** 2 + np.eye(2) * (self.floor ** 2 + extra)) * self.corr
        return robust_update(f, g[1:3] - pred, H, R, CHI2_2)


def run_arbiter(seq, m, gyro_bias=0.0, seed=0, **o):
    """the existing C++ ArbiterFilter in closed loop with the black-box map localizer (resets served)."""
    import os
    import subprocess
    rng = np.random.default_rng(seed)
    dr = DeadReckoning(seq, gyro_bias)
    ev = events(seq, o.get('scan_every', 2))
    t0 = ev[0][0]
    pose0, cov0 = start(seq, t0, rng)
    loc = MapLocalizer(m, pose0, cov0, honest=o.get('honest', True))
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arbiter_server')
    args = [f'{k}={v}' for k, v in o.items() if k in ('quality_min', 'quality_good', 'max_sigma')]
    p = subprocess.Popen([exe] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(line):
        p.stdin.write(line + '\n')
        p.stdin.flush()
        return [float(v) for v in p.stdout.readline().split()]
    p.stdin.write(f'I {t0} {pose0[0]} {pose0[1]} {pose0[2]} 0.3 0.06\n')
    rows, tp, last_epoch, pts = [], t0, t0, None
    for t, kind, i in ev:
        if t > tp:
            d, dyaw, *_ = delta = dr.delta(tp, t)
            p.stdin.write(f'P {t} {d[0]} {d[1]} {dyaw}\n')
        if kind == 0:
            pts = seq.scan2d(i)
            if t > tp:
                loc.step(delta, pts)
        elif t > tp:
            loc.f.predict(delta)
        if (kind == 1 or t - last_epoch >= 1.5) and pts is not None:
            z, R, q = loc.output()
            g = seq.gps[i] if kind == 1 else None
            line = f'E {t} 1 {z[0]} {z[1]} {z[2]} {R[0, 0]} {R[1, 1]} {R[2, 2]} {q} '
            line += f'1 {g[1]} {g[2]} {g[3]} {g[4]}' if g is not None else '0 0 0 1 1'
            r = ask(line)
            last_epoch = t
            if r[10] > 0.5:
                loc.reset(np.array(r[11:14]), np.diag(r[14:17]), pts)
                p.stdin.write(f'R {t}\n')
        if kind == 0:
            x = ask(f'Q {t}')
            rows.append((t, x[0], x[1], x[2], np.sqrt(x[3] + x[4]), loc.quality, 0, 0, 0, 0))
        tp = t
    p.stdin.close()
    p.wait()
    return np.array(rows)


def run_core(seq, m, gyro_bias=0.0, seed=0, **o):
    """the C++ ArbiterCore (easynav_arbiter_localizer) in closed loop with the black-box map localizer."""
    import os
    import subprocess
    rng = np.random.default_rng(seed)
    dr = DeadReckoning(seq, gyro_bias)
    # degraded inputs (ablations): odom_scale (wheel distance), gnss_sigma_scale (reported deviations: < 1
    # optimistic, > 1 pessimistic), gnss_nocov (no covariance at all), gnss_shift (georeference error)
    if o.get('odom_scale', 1.0) != 1.0:
        dr.x, dr.y, dr.dist = dr.x * o['odom_scale'], dr.y * o['odom_scale'], dr.dist * o['odom_scale']
    if o.get('odom_slip', 0.0):               # wheel spin: 3 s bursts every 20 s, the distance times odom_slip
        burst = ((dr.t - dr.t[0]) % 20.0) < 3.0
        k = np.where(burst, o['odom_slip'], 1.0)
        dr.x = np.cumsum(np.diff(dr.x, prepend=dr.x[0]) * k) + dr.x[0]
        dr.y = np.cumsum(np.diff(dr.y, prepend=dr.y[0]) * k) + dr.y[0]
        dr.dist = np.cumsum(np.diff(dr.dist, prepend=dr.dist[0]) * k) + dr.dist[0]
    seq.gps = seq.gps.copy()
    seq.gps[:, 3:6] *= o.get('gnss_sigma_scale', 1.0) ** 2
    if o.get('gnss_nocov', False):
        seq.gps[:, 3:6] = 0.0
    if o.get('gnss_shift', 0.0):
        seq.gps[:, 1] += o['gnss_shift']
        seq.gps[:, 2] -= o['gnss_shift'] * 2 / 3
    ev = events(seq, o.get('scan_every', 2))
    t0 = ev[0][0]
    pose0, cov0 = start(seq, t0, rng)
    loc = MapLocalizer(m, pose0, cov0, honest=o.get('honest', True))
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arbiter_core_server')
    args = [f'{k}={v}' for k, v in o.items() if k in ('offset_sigma', 'gnss_corr', 'map_corr', 'increment_floor', 'resets', 'min_quality', 'pull', 'good_quality', 'scale_sigma', 'gnss_teaches', 'full_quality', 'ci', 'pda', 'autofloor', 'acorr', 'hat')]
    p = subprocess.Popen([exe] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(line):
        p.stdin.write(line + '\n')
        p.stdin.flush()
        return [float(v) for v in p.stdout.readline().split()]
    p.stdin.write(f'I {t0} {pose0[0]} {pose0[1]} {pose0[2]} 0.3 0.06\n')
    rows, tp = [], t0
    for t, kind, i in ev:
        if t > tp:
            d, dyaw, *_ = delta = dr.delta(tp, t)
            p.stdin.write(f'P {t} {d[0]} {d[1]} {dyaw}\n')
        if kind == 1:
            if t > tp:
                loc.f.predict(delta)
            g = seq.gps[i]
            p.stdin.write(f'G {t} {g[1]} {g[2]} {g[3]} {g[4]} {g[5]}\n')
        else:
            pts = seq.scan2d(i)
            if t > tp:
                loc.step(delta, pts)
            z, R, q = loc.output()
            r = ask(f'A {t} {z[0]} {z[1]} {z[2]} {R[0, 0]} {R[1, 1]} {R[2, 2]} {q}')
            if r[3] > 0.5:
                loc.reset(np.array(r[4:7]), np.diag(r[7:10]), pts)
                p.stdin.write('R 0\n')
            x = ask(f'Q {t}')
            rows.append((t, x[0], x[1], x[2], np.sqrt(x[3] + x[4]), q, 0, 0, 0, np.sqrt(x[5])))
        tp = t
    p.stdin.close()
    p.wait()
    return np.array(rows)


def run(seq, m, method, gyro_bias=0.0, seed=0, **o):
    if method == 'core':
        return run_core(seq, m, gyro_bias, seed, **o)
    if method == 'arbiter':
        return run_arbiter(seq, m, gyro_bias, seed, **o)
    rng = np.random.default_rng(seed)
    dr = DeadReckoning(seq, gyro_bias)
    if o.get('gnss_shift', 0.0):               # a georeference error: every fix shifted (shift, -2/3 shift) m
        seq.gps = seq.gps.copy()
        seq.gps[:, 1] += o['gnss_shift']
        seq.gps[:, 2] -= o['gnss_shift'] * 2 / 3
    ev = events(seq, o.get('scan_every', 2))
    t0 = ev[0][0]
    pose0, cov0 = start(seq, t0, rng)
    use_gnss = method not in ('map',)
    use_map = method not in ('gnss',)
    gb = o.get('gyro_state', True)
    f = PoseFilter(pose0, cov0, extra=2, gyro_bias=gb)
    gn = GnssOffset(f.nb, sigma=o.get('gnss_sigma', 2.0), tau=o.get('gnss_tau', 120.0), k=o.get('gnss_k', 1.0),
                    offset=o.get('gnss_offset', True), adapt=o.get('adapt', False), floor=o.get('gnss_floor', 0.3), corr=o.get('gnss_corr', 1.0))
    gn.init(f)
    loc = None
    if method in ('map', 'loose'):
        loc = MapLocalizer(m, pose0, cov0, honest=o.get('honest', True))
    feedback = o.get('feedback', True)
    use_quality = o.get('use_quality', True)
    corr = o.get('corr', 5.0)                  # loose: the localizer's output is a filtered estimate: its
    min_overlap = o.get('min_overlap', 0.2)    # errors last; inflation of its covariance when fused
    seed_period = o.get('seed_period', 5.0)
    last_seed, lost_since, last_search, strikes = -1e9, None, -1e9, 0
    rows = []
    tp = t0
    for t, kind, i in ev:
        if t > tp:
            delta = dr.delta(tp, t)
            F, Q = gn.dynamics(t - tp)
            f.predict(delta, Q, F)
            if loc is not None and kind != 0:
                loc.f.predict(delta)
        if kind == 1:
            if use_gnss:
                gn.update(f, seq.gps[i], dr.at(t))
            tp = t
            continue
        pts = seq.scan2d(i)
        ov = np.nan
        if method == 'map':
            loc.step(dr.delta(tp, t) if t > tp else (np.zeros(2), 0, 0, 0, 0), pts)
            f.x[:3], f.P[:3, :3], ov = loc.output()
        elif method == 'loose':
            if t > tp:
                loc.step(delta, pts)
            z, R, q = loc.output()
            ov = q
            valid = q >= min_overlap if use_quality else True
            nis = 0.0
            if valid:
                R = R * corr
                if use_quality and not loc.honest:
                    R = R + reg_cov(np.eye(3) * 1e12, q) - reg_cov(np.eye(3) * 1e12, 1.0)
                nu = z - f.x[:3]
                nu[2] = wrap(nu[2])
                H = np.zeros((3, len(f.x)))
                H[:, :3] = np.eye(3)
                nis, _ = f.innovation(nu, H, R)
                strikes = strikes + 1 if nis > CHI2_3 else 0
                # the one with evidence wins: a localizer that explains its data and keeps disagreeing
                # re-anchors the filter (its covariance is opened to the disagreement)
                if strikes >= 3 and (q >= 0.5 if use_quality else False):
                    f.P[:3, :3] += np.outer(nu, nu)
                    strikes = 0
                robust_update(f, nu, H, R, CHI2_3)
            # feedback: a localizer that is lost (or, without quality, rejected for long) is re-seeded
            bad = (not valid) if use_quality else strikes >= 25
            lost_since = (lost_since if lost_since is not None else t) if bad else None
            if feedback and bad and t - lost_since >= 2.0 and t - last_seed >= seed_period:
                last_seed = t
                loc.reset(f.x[:3].copy(), f.P[:3, :3] + np.diag([0.1, 0.1, 0.02]) ** 2, pts)
        elif method == 'tight':
            x, Hr, ov = register(m, pts, f.x[:3])
            sig = np.sqrt(max(f.P[0, 0], f.P[1, 1]))
            if sig > o.get('search_sigma', 0.4) and t - last_search >= seed_period:
                last_search = t
                xs, Hs, os_ = search(m, pts, f.x[:3], f.P[:3, :3])
                if os_ > max(ov, 0.5):
                    x, Hr, ov = xs, Hs, os_
            if ov >= min_overlap:
                nu = x - f.x[:3]
                nu[2] = wrap(nu[2])
                H = np.zeros((3, len(f.x)))
                H[:, :3] = np.eye(3)
                robust_update(f, nu, H, reg_cov(Hr, ov) * o.get('tight_corr', 1.0), CHI2_3)
        rows.append((t, f.x[0], f.x[1], f.x[2], np.sqrt(f.P[0, 0] + f.P[1, 1]), ov,
                     f.x[f.nb] if use_gnss else 0, f.x[f.nb + 1] if use_gnss else 0,
                     f.x[3] if gb else 0, np.sqrt(f.P[2, 2])))
        tp = t
    return np.array(rows)
