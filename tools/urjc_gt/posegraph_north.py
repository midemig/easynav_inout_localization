"""Joint map and reference trajectories of the URJC GPS sequences of 2026-11-13 (gps_inout_1/2,
gps_inout_bridge_1, gps_inout_canyon: short names gi1, gi2, gb1, gc1), which run mostly outside
the M03 map (the building north of two_floors and the streets around both).

A pose graph over the keyframes of all the sequences' LiDAR odometry (<name>_lio.npz), in 4 DoF
(x, y, z, yaw; roll/pitch from the LIO, which takes them from the IMU):
  - odometry edges between consecutive keyframes (the LIO's relative motion; sigma grows with the
    distance: 1 cm + 0.5 % horizontal, 2 cm + 1 % vertical, 0.05 deg + 0.05 deg/m);
  - loop edges: GICP of keyframe submaps (+-1 s of scans) of the same sequence (> 20 s apart) or
    of two sequences, for pairs closer than 6 m in the current estimate (5 cm, 0.3 deg);
  - anchor edges: GICP of a keyframe submap against M03 (M03_geo.npy, the frame of p00-p03's
    reference trajectories before F_M03_to_map), where M03 surrounds it (5 cm, 0.3 deg); searched
    again in every round from the current estimate;
  - a weak GNSS prior (10 m) only to fix the frame of a sequence that nothing else ties.
Gauss-Newton with per-edge Cauchy weights (IRLS); three rounds (candidates searched again with the updated estimate), then
the same edges in 6 DoF (roll/pitch corrected too: the LIO's height drift comes from its pitch). The GNSS does not
shape the result (its weight is negligible next to the anchors), so it can be evaluated against it.

Writes <name>_geo.npz (stamps, poses of base_link in the M03 frame, per scan: the keyframe
corrections interpolated over the LIO), <name>_ref_map.npz (stamps, poses = F_M03_to_map @ poses,
valid), north_map_geo.npy (the new scans' cloud, voxel 0.1, M03 frame), north_graph.json (edges,
residuals) and north_graph.png.
usage: python3 -P posegraph_north.py gi1 gi2 gb1 gc1
"""
import json
import sys
import time

import numpy as np
import small_gicp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from build_cloud import scan_points_base, T_bl_laser
from gps_fit import fit_traj, gps_utm
from scans_io import load_scans
from se3 import inv, log, exp_scaled, yaw_of

ORIGIN = np.array([430170.0, 4459530.0])
LEVER = np.array([-0.240, 0.095])
NT = 12
KF_DIST, KF_YAW, KF_TIME = 1.5, np.radians(15.0), 5.0
SUB_HALF = 10                       # scans each side in a keyframe's submap
LOOP_DIST, LOOP_DT = 6.0, 20.0
SIG_LOOP = np.array([0.05, 0.05, 0.05, np.radians(0.3)])
SIG_ANCHOR = np.array([0.05, 0.05, 0.05, np.radians(0.3)])
SIG_GNSS = 10.0
tic = time.time()
names = sys.argv[1:]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ------------------------------------------------------------------ sequences and keyframes
SEQ = {}
for s in names:
    L = np.load(s + '_lio.npz'); B = np.load(s + '_basic.npz')
    P, st = L['poses'], L['stamps']
    t = st * 1e-9
    y = np.array([yaw_of(T) for T in P])
    ant = P[:, :2, 3] + np.stack([np.cos(y) * LEVER[0] - np.sin(y) * LEVER[1],
                                  np.sin(y) * LEVER[0] + np.cos(y) * LEVER[1]], 1)
    Rm, tr, rms, _, sel, keep = fit_traj(t, ant, B['gps'], max_sigma=2.5)
    kf = [0]
    for k in range(1, len(P)):
        a = P[kf[-1]]
        if (np.linalg.norm(P[k, :3, 3] - a[:3, 3]) > KF_DIST or abs(wrap(y[k] - y[kf[-1]])) > KF_YAW
                or t[k] - t[kf[-1]] > KF_TIME):
            kf.append(k)
    if kf[-1] != len(P) - 1:
        kf.append(len(P) - 1)
    kf = np.array(kf)
    SEQ[s] = dict(P=P, st=st, t=t, yaw=y, kf=kf, scans=load_scans(s), gps=B['gps'],
                  g_yaw=np.arctan2(Rm[1, 0], Rm[0, 0]), g_t=tr - ORIGIN, g_rms=rms)
    print('%s: %d scans, %d keyframes, GNSS fit rms %.2f m (%d fixes)' % (s, len(P), len(kf), rms, keep.sum()),
          flush=True)

# global keyframe list
KF = []                     # (seq, scan index)
for s in names:
    SEQ[s]['k0'] = len(KF)
    KF += [(s, k) for k in SEQ[s]['kf']]
NK = len(KF)


def lio(i):
    s, k = KF[i]
    return SEQ[s]['P'][k]


def tilt(i):
    """The LIO rotation without its yaw (kept fixed)."""
    T = lio(i)
    return Rz(-yaw_of(T)) @ T[:3, :3]


TILT = np.array([tilt(i) for i in range(NK)])


def pose_of(v, i):
    T = np.eye(4); T[:3, :3] = Rz(v[3]) @ TILT[i]; T[:3, 3] = v[:3]
    return T


# M03 and the floor heights of the earlier runs (initial z)
M03 = np.load('M03_geo.npy').astype(np.float64)
z_lower = np.load('p00_ref_M03.npz')['poses'][:50, 2, 3].mean()
m03_xy = cKDTree(np.unique(np.floor(M03[:, :2]), axis=0) + 0.5)
m03_tgt, m03_tree = small_gicp.preprocess_points(M03, downsampling_resolution=0.2, num_neighbors=20, num_threads=NT)
print('M03 %d pts, target %d (%.1fs)' % (len(M03), m03_tgt.size(), time.time() - tic), flush=True)

# initial estimate: each sequence's LIO through its GNSS fit, z so that its start is on the lower floor's
# level (fixed by the anchors)
V = np.zeros((NK, 4))
for i, (s, k) in enumerate(KF):
    S = SEQ[s]; T = S['P'][k]
    V[i, :2] = Rz(S['g_yaw'])[:2, :2] @ T[:2, 3] + S['g_t']
    V[i, 2] = T[2, 3] - S['P'][0, 2, 3] + z_lower
    V[i, 3] = wrap(yaw_of(T) + S['g_yaw'])


# ------------------------------------------------------------------ submaps
def submap(i):
    s, k = KF[i]; S = SEQ[s]
    T0 = S['P'][k]; Ti = inv(T0)
    pts = []
    for j in range(max(0, k - SUB_HALF), min(len(S['P']), k + SUB_HALF + 1)):
        D = inv(S['P'][j - 1]) @ S['P'][j] if j > 0 else None
        dt = (S['st'][j] - S['st'][j - 1]) * 1e-9 if j > 0 else 0.1
        p = scan_points_base(S['scans'], j, D, max(dt, 1e-3))
        r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
        p = p[(r < 30.0)]
        Tj = Ti @ S['P'][j]
        pts.append((Tj[:3, :3] @ p.T).T + Tj[:3, 3])
    p = np.concatenate(pts)
    return small_gicp.preprocess_points(p, downsampling_resolution=0.25, num_neighbors=10, num_threads=NT)


SUB = {}


def get_sub(i):
    if i not in SUB:
        SUB[i] = submap(i)
    return SUB[i]


def to4(T_i_world_tilt_i, T_rel):
    """4-DoF relative measurement (dp in i's yaw frame, dyaw) of a relative pose T_rel = inv(T_i) T_j,
    given i's tilt."""
    dp = T_i_world_tilt_i @ T_rel[:3, 3]
    dyaw = yaw_of(np.block([[T_i_world_tilt_i @ T_rel[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]))
    return np.r_[dp, dyaw]


def gicp(tgt, tree, src, T, dists):
    for d in dists:
        r = small_gicp.align(tgt, src, tree, T, registration_type='GICP', max_correspondence_distance=d,
                             num_threads=NT, max_iterations=30)
        T = r.T_target_source
    return T, r


# ------------------------------------------------------------------ edges
odo = []                    # (i, j, z4, sigma4)
for s in names:
    S = SEQ[s]; k0 = S['k0']
    for a in range(len(S['kf']) - 1):
        i, j = k0 + a, k0 + a + 1
        Ti, Tj = lio(i), lio(j)
        z = np.r_[Rz(-yaw_of(Ti)) @ (Tj[:3, 3] - Ti[:3, 3]), wrap(yaw_of(Tj) - yaw_of(Ti))]
        d = np.linalg.norm(z[:3])
        odo.append((i, j, z, np.r_[0.01 + 0.005 * d, 0.01 + 0.005 * d, 0.02 + 0.01 * d,
                                   np.radians(0.05) + np.radians(0.05) * d]))
gnss = []                   # (i, xy, sigma)
for i, (s, k) in enumerate(KF):
    S = SEQ[s]; g = S['gps']
    tg = g[:, 0] * 1e-9
    m = np.argmin(abs(tg - S['t'][k]))
    if abs(tg[m] - S['t'][k]) < 0.6 and np.sqrt(g[m, 6]) < 2.5:
        gnss.append((i, gps_utm(g[m:m + 1])[0] - ORIGIN, SIG_GNSS))


def find_loops(V, done):
    xy = cKDTree(V[:, :3])
    out = []
    pairs = xy.query_pairs(LOOP_DIST)
    seq_of = np.array([names.index(s) for s, _ in KF])
    tk = np.array([SEQ[s]['t'][k] for s, k in KF])
    cand = [(i, j) for i, j in pairs if (seq_of[i] != seq_of[j] or abs(tk[i] - tk[j]) > LOOP_DT)
            and abs(V[i, 2] - V[j, 2]) < 2.0]
    # at most one pair per (keyframe, other pass): thin by taking every 3rd keyframe of i
    cand = [(min(i, j), max(i, j)) for i, j in cand if min(i, j) % 3 == 0]
    cand = sorted(set(cand) - done)
    for i, j in cand:
        Ti, Tj = pose_of(V[i], i), pose_of(V[j], j)
        ti, tri = get_sub(i); tj, _ = get_sub(j)
        T, r = gicp(ti, tri, tj, inv(Ti) @ Tj, [3.0, 1.0, 0.5])
        frac = r.num_inliers / max(tj.size(), 1)
        corr = np.linalg.norm((inv(inv(Ti) @ Tj) @ T)[:3, 3])
        H = r.H[3:, 3:]
        ev = np.linalg.eigvalsh(0.5 * (H + H.T))
        if frac > 0.7 and corr < 3.0 and ev[0] / max(ev[-1], 1e-12) > 0.02:
            out.append((i, j, to4(TILT[i], T), SIG_LOOP, frac, T))
        done.add((i, j))
    return out


def find_anchors(V, done):
    out = []
    for i in range(NK):
        if i in done:
            continue
        # M03 around the keyframe: occupied 1 m cells within 15 m in at least 5 of 8 sectors
        near = m03_xy.query_ball_point(V[i, :2], 15.0)
        if len(near) < 50:
            continue
        d = m03_xy.data[near] - V[i, :2]
        sect = np.unique(np.floor((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (np.pi / 4)).astype(int) % 8)
        if len(sect) < 5:
            continue
        done.add(i)
        src, _ = get_sub(i)
        T0 = pose_of(V[i], i)
        T, r = gicp(m03_tgt, m03_tree, src, T0, [3.0, 1.0, 0.5])
        frac = r.num_inliers / max(src.size(), 1)
        H = r.H[3:, 3:]
        ev = np.linalg.eigvalsh(0.5 * (H + H.T))
        cond = ev[0] / max(ev[-1], 1e-12)
        corr = np.linalg.norm((inv(T0) @ T)[:3, 3])
        if frac > 0.6 and cond > 0.02 and corr < 3.0:
            out.append((i, np.r_[T[:3, 3], yaw_of(T)], SIG_ANCHOR, frac, T))
    return out


# ------------------------------------------------------------------ optimization
def dRzT(y):
    """d Rz(-y) / dy"""
    c, s_ = np.cos(y), np.sin(y)
    return np.array([[-s_, c, 0], [-c, -s_, 0], [0, 0, 0.0]])


def residuals(x, loops, anchors):
    """Whitened residual blocks: list of (kind, idx, r, J blocks {var: 4-col jacobian})."""
    X = x.reshape(-1, 4)
    out = []
    for kind, edges in (('odo', odo), ('loop', loops)):
        for i, j, z, sg, *_ in edges:
            vi, vj = X[i], X[j]
            A_ = Rz(-vi[3]); d = vj[:3] - vi[:3]
            r = np.r_[A_ @ d - z[:3], wrap(vj[3] - vi[3] - z[3])] / sg
            Ji = np.zeros((4, 4)); Jj = np.zeros((4, 4))
            Ji[:3, :3] = -A_; Ji[:3, 3] = dRzT(vi[3]) @ d; Ji[3, 3] = -1
            Jj[:3, :3] = A_; Jj[3, 3] = 1
            out.append((kind, r, {i: Ji / sg[:, None], j: Jj / sg[:, None]}))
    for i, z, sg, *_ in anchors:
        e = X[i] - z; e[3] = wrap(e[3])
        out.append(('anchor', e / sg, {i: np.eye(4) / sg[:, None]}))
    for i, xy, sg in gnss:
        y = X[i, 3]; c, s_ = np.cos(y), np.sin(y)
        Rl = np.array([c * LEVER[0] - s_ * LEVER[1], s_ * LEVER[0] + c * LEVER[1]])
        r = (X[i, :2] + Rl - xy) / sg
        J = np.zeros((2, 4)); J[:, :2] = np.eye(2); J[:, 3] = np.array([-Rl[1], Rl[0]])
        out.append(('gnss', r, {i: J / sg}))
    return out


def solve(V, loops, anchors, iters=40, c=3.0):
    """Gauss-Newton with per-edge Cauchy weights (IRLS) and a little Levenberg damping."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    x = V.ravel().copy(); n = len(x); lam = 1e-4
    for it in range(iters):
        blocks = residuals(x, loops, anchors)
        rows, cols, vals = [], [], []
        g = np.zeros(n)
        cost = 0.0
        for kind, r, J in blocks:
            q = float(r @ r)
            w = 1.0 if kind == 'odo' else 1.0 / (1.0 + q / c ** 2)
            cost += q if kind == 'odo' else c ** 2 * np.log1p(q / c ** 2)
            for a, Ja in J.items():
                g[4 * a:4 * a + 4] += w * Ja.T @ r
                for b, Jb in J.items():
                    H = w * Ja.T @ Jb
                    ii, jj = np.meshgrid(np.arange(4 * a, 4 * a + 4), np.arange(4 * b, 4 * b + 4), indexing='ij')
                    rows.append(ii.ravel()); cols.append(jj.ravel()); vals.append(H.ravel())
        H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        H = H + lam * coo_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
        dx = -spsolve(H.tocsc(), g)
        x = x + dx
        x[3::4] = wrap(x[3::4])
        if np.max(np.abs(dx)) < 1e-4:
            break
    blocks = residuals(x, loops, anchors)
    res = {k: np.array([np.linalg.norm(r) / np.sqrt(len(r)) for kk, r, _ in blocks if kk == k])
           for k in ('odo', 'loop', 'anchor', 'gnss')}
    return x.reshape(-1, 4), res


loops, anchors, done_l, done_a = [], [], set(), set()
for rnd in range(3):
    anchors = find_anchors(V, set())   # again from the current estimate: the first one carries the
                                       # GNSS session bias, and GICP stays in a local minimum near it
    loops += find_loops(V, done_l)
    V, res = solve(V, loops, anchors)
    rms = lambda a_: float(np.sqrt(np.mean(a_ ** 2))) if len(a_) else 0.0  # noqa: E731
    print('round %d: %d loops, %d anchors; whitened RMS odo %.2f loops %.2f (>3: %d) anchors %.2f (>3: %d) '
          'gnss %.2f (%.0fs)' % (rnd, len(loops), len(anchors), rms(res['odo']), rms(res['loop']),
                                 int((res['loop'] > 3).sum()), rms(res['anchor']), int((res['anchor'] > 3).sum()),
                                 rms(res['gnss']), time.time() - tic), flush=True)
    for s in names:
        S = SEQ[s]; idx = np.arange(S['k0'], S['k0'] + len(S['kf']))
        na = sum(1 for a in anchors if S['k0'] <= a[0] < S['k0'] + len(S['kf']))
        nl = sum(1 for lp in loops if S['k0'] <= lp[0] < S['k0'] + len(S['kf']) or S['k0'] <= lp[1] < S['k0'] + len(S['kf']))
        print('    %s: %d anchors, %d loops' % (s, na, nl), flush=True)

# ------------------------------------------------------------------ 6-DoF stage
# The 4-DoF graph corrects the LIO's height drift but keeps its roll/pitch, whose error made that
# drift: the scans' ground then disagrees between scans. Same edges in 6 DoF (rotation SO(3),
# translation R^3, small-residual jacobians), from the 4-DoF solution.
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def rotlog(Rm):
    return R.from_matrix(Rm).as_rotvec()


def solve6(T0, loops, anchors, iters=30, c=3.0):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    T = [t.copy() for t in T0]
    n = 6 * len(T)
    for it in range(iters):
        blocks = []
        rel = [(i, j, inv(lio(i)) @ lio(j), np.r_[np.full(3, sg[3]), sg[:3]], 'odo') for i, j, _, sg in odo]
        rel += [(i, j, Z, np.r_[np.full(3, sg[3]), sg[:3]], 'loop') for i, j, _, sg, _, Z in loops]
        for i, j, Z, sg, kind in rel:
            Ri, Rj, ti, tj = T[i][:3, :3], T[j][:3, :3], T[i][:3, 3], T[j][:3, 3]
            d = Ri.T @ (tj - ti)
            r = np.r_[rotlog(Z[:3, :3].T @ Ri.T @ Rj), d - Z[:3, 3]] / sg
            Ji = np.zeros((6, 6)); Jj = np.zeros((6, 6))
            Ji[:3, :3] = -(Rj.T @ Ri); Jj[:3, :3] = np.eye(3)
            Ji[3:, :3] = skew(d); Ji[3:, 3:] = -Ri.T; Jj[3:, 3:] = Ri.T
            blocks.append((kind, r, {i: Ji / sg[:, None], j: Jj / sg[:, None]}))
        for i, _, sg, _, Z in anchors:
            sg6 = np.r_[np.full(3, sg[3]), sg[:3]]
            r = np.r_[rotlog(Z[:3, :3].T @ T[i][:3, :3]), T[i][:3, 3] - Z[:3, 3]] / sg6
            blocks.append(('anchor', r, {i: np.eye(6) / sg6[:, None]}))
        for i, xy, sg in gnss:
            Ri = T[i][:3, :3]; L3 = np.r_[LEVER, 0.0]
            r = ((T[i][:3, 3] + Ri @ L3)[:2] - xy) / sg
            J = np.zeros((2, 6)); J[:, :3] = (-Ri @ skew(L3))[:2]; J[:, 3:5] = np.eye(2)
            blocks.append(('gnss', r, {i: J / sg}))
        rows, cols, vals = [], [], []
        g = np.zeros(n)
        for kind, r, J in blocks:
            q = float(r @ r)
            w = 1.0 if kind == 'odo' else 1.0 / (1.0 + q / c ** 2)
            for a_, Ja in J.items():
                g[6 * a_:6 * a_ + 6] += w * Ja.T @ r
                for b_, Jb in J.items():
                    ii, jj = np.meshgrid(np.arange(6 * a_, 6 * a_ + 6), np.arange(6 * b_, 6 * b_ + 6), indexing='ij')
                    rows.append(ii.ravel()); cols.append(jj.ravel()); vals.append((w * Ja.T @ Jb).ravel())
        H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        H = H + 1e-6 * coo_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
        dx = -spsolve(H.tocsc(), g).reshape(-1, 6)
        for k in range(len(T)):
            T[k][:3, :3] = T[k][:3, :3] @ R.from_rotvec(dx[k, :3]).as_matrix()
            T[k][:3, 3] += dx[k, 3:]
        if np.max(np.abs(dx)) < 1e-5:
            break
    res = {k: np.array([np.linalg.norm(r) / np.sqrt(len(r)) for kk, r, _ in blocks if kk == k])
           for k in ('odo', 'loop', 'anchor', 'gnss')}
    return T, res


T6, res6 = solve6([pose_of(V[i], i) for i in range(NK)], loops, anchors)
rms = lambda a_: float(np.sqrt(np.mean(a_ ** 2))) if len(a_) else 0.0  # noqa: E731
print('6-DoF: whitened RMS odo %.2f loops %.2f (>3: %d) anchors %.2f (>3: %d) gnss %.2f; tilt change median %.2f deg '
      'max %.2f (%.0fs)' % (rms(res6['odo']), rms(res6['loop']), int((res6['loop'] > 3).sum()), rms(res6['anchor']),
                            int((res6['anchor'] > 3).sum()), rms(res6['gnss']),
                            np.degrees(np.median([np.arccos(np.clip(T6[i][2, 2] * 1, -1, 1)) - np.arccos(np.clip(lio(i)[2, 2], -1, 1)) for i in range(NK)])),
                            np.degrees(np.max([abs(np.arccos(np.clip(T6[i][2, 2], -1, 1)) - np.arccos(np.clip(lio(i)[2, 2], -1, 1))) for i in range(NK)])),
                            time.time() - tic), flush=True)


# ------------------------------------------------------------------ per-scan poses and outputs
F = np.load('F_M03_to_map.npy')
summary = dict(sequences={}, loops=len(loops), anchors=len(anchors))
cloud = []
for s in names:
    S = SEQ[s]; idx = np.arange(S['k0'], S['k0'] + len(S['kf']))
    Cs = np.array([T6[i] @ inv(lio(i)) for i in idx])                # world <- LIO correction per keyframe
    kf, P = S['kf'], S['P']
    out = np.zeros_like(P)
    for a in range(len(kf) - 1):
        k0, k1 = kf[a], kf[a + 1]
        E = inv(Cs[a]) @ Cs[a + 1]
        rv, tv = log(E)
        u = (S['t'][k0:k1] - S['t'][k0]) / max(S['t'][k1] - S['t'][k0], 1e-9)
        Rs, ts = exp_scaled(rv, tv, u)
        for n, k in enumerate(range(k0, k1)):
            Ck = Cs[a].copy()
            D = np.eye(4); D[:3, :3] = Rs[n]; D[:3, 3] = ts[n]
            out[k] = Ck @ D @ P[k]
    out[kf[-1]] = Cs[-1] @ P[kf[-1]]
    np.savez(s + '_geo.npz', stamps=S['st'], poses=out)
    Pm = np.einsum('ij,njk->nik', F, out)
    np.savez(s + '_ref_map.npz', stamps=S['st'], poses=Pm, valid=np.ones(len(Pm), bool))
    # residuals against the GNSS (antenna), for the record
    g = S['gps']; tg = g[:, 0] * 1e-9; ok = np.sqrt(g[:, 6]) < 2.5
    yy = np.array([yaw_of(T) for T in out])
    ant = out[:, :2, 3] + np.stack([np.cos(yy) * LEVER[0] - np.sin(yy) * LEVER[1],
                                    np.sin(yy) * LEVER[0] + np.cos(yy) * LEVER[1]], 1)
    ax = np.interp(tg, S['t'], ant[:, 0]); ay = np.interp(tg, S['t'], ant[:, 1])
    e = gps_utm(g) - ORIGIN - np.stack([ax, ay], 1)
    na = sum(1 for a_ in anchors if S['k0'] <= a_[0] < S['k0'] + len(S['kf']))
    summary['sequences'][s] = dict(keyframes=len(kf), anchors=na, gnss_err_sigma_lt_2p5=dict(
        mean=np.mean(e[ok], 0).tolist(), rms=float(np.sqrt(np.mean(np.sum(e[ok] ** 2, 1)))), n=int(ok.sum())),
        correction_vs_gnss_fit=float(np.max(np.linalg.norm(out[:, :2, 3] - (np.einsum(
            'ij,nj->ni', Rz(S['g_yaw'])[:2, :2], P[:, :2, 3]) + S['g_t']), axis=1))))
    print('%s: GNSS (sigma<2.5) vs reference: mean %s rms %.2f m (%d fixes)' % (
        s, np.round(np.mean(e[ok], 0), 2), summary['sequences'][s]['gnss_err_sigma_lt_2p5']['rms'], ok.sum()), flush=True)
    for k in range(0, len(out), 3):
        D = inv(P[k - 1]) @ P[k] if k > 0 else None
        dt = (S['st'][k] - S['st'][k - 1]) * 1e-9 if k > 0 else 0.1
        p = scan_points_base(S['scans'], k, D, max(dt, 1e-3))
        r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
        p = np.asarray(small_gicp.voxelgrid_sampling(p[r < 30.0], 0.1).points())[:, :3]
        cloud.append((out[k, :3, :3] @ p.T).T + out[k, :3, 3])
C = np.asarray(small_gicp.voxelgrid_sampling(np.concatenate(cloud), 0.1).points())[:, :3].astype(np.float32)
np.save('north_map_geo.npy', C)
Xf = V
summary['anchor_list'] = []
for i, z, sg, f, _ in anchors:
    e = Xf[i] - z; e[3] = wrap(e[3])
    summary['anchor_list'].append(dict(seq=KF[i][0], scan=int(KF[i][1]), xy=Xf[i, :2].round(2).tolist(),
                                       frac=float(f), dxy=float(np.hypot(e[0], e[1])), dz=float(e[2]),
                                       dyaw_deg=float(np.degrees(e[3]))))
summary['loop_residuals'] = []
for i, j, z, sg, f, _ in loops:
    vi, vj = Xf[i], Xf[j]
    r = np.r_[Rz(-vi[3]) @ (vj[:3] - vi[:3]) - z[:3], wrap(vj[3] - vi[3] - z[3])]
    summary['loop_residuals'].append(dict(a=KF[i][0], b=KF[j][0], dxy=float(np.hypot(r[0], r[1])), dz=float(r[2]),
                                          dyaw_deg=float(np.degrees(r[3]))))
summary['loop_list'] = [dict(i=int(i), j=int(j), a=KF[i][0], b=KF[j][0], frac=float(f)) for i, j, _, _, f, _ in loops]
json.dump(summary, open('north_graph.json', 'w'), indent=1)
print('north map %d pts; done %.0fs' % (len(C), time.time() - tic), flush=True)

import matplotlib; matplotlib.use('Agg')  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(12, 14))
m = M03[::20]; ax.scatter(m[:, 0], m[:, 1], s=0.05, c='0.75')
c = C[::10]; ax.scatter(c[:, 0], c[:, 1], s=0.05, c='0.45')
for s, col in zip(names, ['tab:red', 'tab:blue', 'tab:green', 'tab:purple']):
    idx = np.arange(SEQ[s]['k0'], SEQ[s]['k0'] + len(SEQ[s]['kf']))
    ax.plot(V[idx, 0], V[idx, 1], '-', c=col, lw=1, label=s)
for i, j, *_ in loops:
    ax.plot(V[[i, j], 0], V[[i, j], 1], 'k-', lw=0.3)
for i, *_ in anchors:
    ax.plot(V[i, 0], V[i, 1], 'o', mfc='none', mec='orange', ms=4)
ax.set_aspect('equal'); ax.legend(); fig.savefig('north_graph.png', dpi=90)
