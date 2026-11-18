"""Relocalize a run's LiDAR odometry (<name>_lio.npz) against the M03 map cloud (geo frame).

Steps
  (a) initial 2D rigid transform (yaw + xy) from a GPS fit of the LIO trajectory (gps_fit.fit_traj);
  (b) global rigid refinement: whole-run cloud (build_cloud.accumulate, voxel 0.1) GICP'd against
      M03 coarse-to-fine (as align_runs.py), then the first 30 s of the run alone (reduces the
      effect of LIO drift on the starting pose);
  (c) per-scan refinement: each deskewed scan is GICP'd against a KD-tree of M03 (downsampled
      0.2 m) with prior = previous refined pose x LIO relative motion, max correspondence 1.0
      then 0.5 m. The translation correction is damped along weakly constrained directions of the
      GICP Hessian. Registrations with inlier fraction < --min-frac (or an implausible jump w.r.t.
      the prior) are rejected and the prior is kept.

Usage: python3 -P relocalize_m03.py <name> [<out_prefix>] [options]
Options (defaults reproduce the plain forward pass used for p00v / p01):
  --start-floors   the whole-run alignment gives only xy/yaw of the run ends; z is seeded at each
                   floor level of the existing GT (lower: p00 start, upper: p03 start) and the
                   first-30-s cloud is aligned from both; the better inlier fraction wins. Needed
                   when the whole-run alignment lands between floors (LIO z drift, p02).
  --min-frac F     minimum inlier fraction to accept a registration (default 0.5)
  --tilt-gate DEG  reject a registration that changes roll/pitch w.r.t. the prior by more than DEG
  --relock         after 10 consecutive rejections, retry (every 5th scan) with max correspondence
                   4, 2, 1, 0.5 m; accepted only with >= 80 % inliers and a bounded jump
  --bidir          also track backwards from the end (seeded like the start, from the last 30 s);
                   per scan keep the accepted result (higher inlier fraction if both); scans
                   accepted by neither pass get the LIO motion between the two accepted ends with
                   the closure residual distributed linearly in time, and are flagged invalid.

Writes <out>_ref_M03.npz (stamps, poses, info), <out>_ref_map.npz (stamps, poses = F @ poses,
valid) and <out>_gt_check.png.  info columns: error, num_inliers, num_points, accepted (1/0),
|translation correction| (m), rotation correction (deg), lambda_min/lambda_max of the translational
block of the GICP Hessian (degeneracy indicator) [, with --bidir: source 0 forward / 1 backward /
2 interpolated].
"""
import sys, time
import numpy as np
import small_gicp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from se3 import T_from, inv, yaw_of, log, exp_scaled
from scans_io import load_scans
from build_cloud import accumulate, scan_points_base, T_bl_laser
from gps_fit import fit_traj

ORIGIN = np.array([430170.0, 4459530.0])   # geo frame = UTM 30N - ORIGIN (georef.py / make_final.py)
LEVER = np.array([-0.240, 0.095])          # GNSS antenna lever arm in base_link (posegraph.LEVER)
NT = 12                                    # threads

argv = sys.argv[1:]


def opt(flag, default=None, cast=float):
    if flag in argv:
        i = argv.index(flag); v = cast(argv[i + 1]); del argv[i:i + 2]
        return v
    return default


def flag(f):
    if f in argv:
        argv.remove(f); return True
    return False


MIN_FRAC = opt('--min-frac', 0.5)
TILT_GATE = opt('--tilt-gate', None)
START_FLOORS = flag('--start-floors'); RELOCK = flag('--relock'); BIDIR = flag('--bidir')
name = argv[0]
out = argv[1] if len(argv) > 1 else name
tic = time.time()

lio = np.load(name + '_lio.npz'); basic = np.load(name + '_basic.npz')
stamps, P_lio = lio['stamps'], lio['poses']
tt = stamps * 1e-9
N = len(stamps)
scans = load_scans(name)
assert len(scans['stamps']) == N and np.all(scans['stamps'] == stamps)
M03 = np.load('M03_geo.npy').astype(np.float64)
F = np.load('F_M03_to_map.npy')
print('%s: %d scans, %.1f s; M03 %d pts; loaded in %.1fs' % (name, N, tt[-1] - tt[0], len(M03), time.time() - tic), flush=True)


def rot_deg(T):
    return np.degrees(np.linalg.norm(R.from_matrix(T[:3, :3]).as_rotvec()))


def orthonormalize(T):
    U, _, Vt = np.linalg.svd(T[:3, :3])
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1; Rm = U @ Vt
    return T_from(Rm, T[:3, 3])


# ---------------------------------------------------------------- (a) GPS fit of the LIO trajectory
yaws = np.array([yaw_of(T) for T in P_lio])
ant_xy = P_lio[:, :2, 3] + np.stack([np.cos(yaws) * LEVER[0] - np.sin(yaws) * LEVER[1],
                                     np.sin(yaws) * LEVER[0] + np.cos(yaws) * LEVER[1]], axis=1)
Rm, t, rms, res, sel, keep = fit_traj(tt, ant_xy, basic['gps'], max_sigma=2.5, delay=0.0)
yaw0 = np.arctan2(Rm[1, 0], Rm[0, 0])
print('(a) GPS fit: %d fixes with sigma<2.5 m, %d inliers (%.0f%%), rms %.2f m, yaw %.1f deg, t_geo = %s' % (
    sel.sum(), keep.sum(), 100.0 * keep.sum() / max(sel.sum(), 1), rms, np.degrees(yaw0), np.round(t - ORIGIN, 2)), flush=True)
if keep.sum() < 20 or rms > 5.0:
    print('WARNING: weak GPS fit', flush=True)
T0 = np.eye(4); T0[:2, :2] = Rm; T0[:2, 3] = t - ORIGIN

# floor candidates (base_link z in the geo frame at the start of the existing runs)
z_lower = np.load('p00_ref_M03.npz')['poses'][:50, 2, 3].mean()
z_upper = np.load('p03_geo.npz')['poses'][:50, 2, 3].mean()
print('    floor candidates (geo z): lower %.3f upper %.3f' % (z_lower, z_upper), flush=True)

# ---------------------------------------------------------------- (b) global rigid refinement
M_run = accumulate(scans, P_lio, stamps, voxel=0.1)
print('(b) run cloud %d pts (%.1fs)' % (len(M_run), time.time() - tic), flush=True)
levels = [(6.0, 0.5), (3.0, 0.4), (1.5, 0.3), (0.7, 0.2), (0.4, 0.2)]
tgts = {}
for dist, ds in levels:
    if ds not in tgts:
        tgts[ds] = small_gicp.preprocess_points(M03, downsampling_resolution=ds, num_threads=NT)
srcs = {ds: small_gicp.preprocess_points(M_run, downsampling_resolution=ds, num_threads=NT)[0] for ds in set(ds for _, ds in levels)}


def coarse_to_fine(T, src_by_ds, levels, label):
    for dist, ds in levels:
        tgt, ttree = tgts[ds]
        src = src_by_ds[ds]
        r = small_gicp.align(tgt, src, ttree, T, registration_type='GICP', max_correspondence_distance=dist,
                             num_threads=NT, max_iterations=50)
        T = r.T_target_source
        frac = r.num_inliers / src.size()
        print('    %s dist %.1f ds %.1f: inliers %d/%d (%.0f%%) err/inl %.4f  t=%s yaw=%.2f' % (
            label, dist, ds, r.num_inliers, src.size(), 100 * frac, r.error / max(r.num_inliers, 1),
            np.round(T[:3, 3], 3), np.degrees(yaw_of(T))), flush=True)
    return T, frac, r.error / max(r.num_inliers, 1)


cands = {}
for lab, z in [('lower', z_lower), ('upper', z_upper)]:
    Tc = T0.copy(); Tc[2, 3] = z
    cands[lab] = coarse_to_fine(Tc, srcs, levels, lab)
best = max(cands, key=lambda k: cands[k][1])
T_glob, frac_glob, err_glob = cands[best]
dz_cands = abs(cands['lower'][0][2, 3] - cands['upper'][0][2, 3])
z_start = (T_glob @ P_lio[0])[2, 3]
floor = 'lower' if abs(z_start - z_lower) < abs(z_start - z_upper) else 'upper'
print('(b) global alignment: best seed %s (inlier %.0f%% vs %.0f%%); seeds converged %.2f m apart in z; '
      'run start at geo z %.2f -> %s floor' % (best, 100 * cands[best][1], 100 * min(c[1] for c in cands.values()),
                                              dz_cands, z_start, floor), flush=True)
if dz_cands > 0.5 and abs(cands['lower'][1] - cands['upper'][1]) < 0.05:
    print('WARNING: floor seeds converged to different solutions with similar inlier ratios; check the result', flush=True)
if min(abs(z_start - z_lower), abs(z_start - z_upper)) > 0.5:
    print('WARNING: the global alignment puts the start %.2f m away from both floor levels%s' % (
        min(abs(z_start - z_lower), abs(z_start - z_upper)), '' if START_FLOORS else ' (consider --start-floors)'), flush=True)


def segment_floor_seed(k0, k1, anchor, label):
    """LIO->geo transform for the scans k0..k1-1: xy/yaw of the anchor scan from the whole-run
    alignment, roll/pitch from the LIO, z at each floor level; aligned from both, best inliers."""
    sub = {'pts': scans['pts'], 'offsets': scans['offsets'][k0:]}
    C = accumulate(sub, P_lio[k0:k1], stamps[k0:k1], voxel=0.1)
    src_by_ds = {ds: small_gicp.preprocess_points(C, downsampling_resolution=ds, num_threads=NT)[0] for ds in (0.4, 0.3, 0.2)}
    A = T_glob @ P_lio[anchor]                       # anchor pose from the whole-run alignment
    yaw = yaw_of(A) - yaw_of(P_lio[anchor])
    res_c = {}
    for lab, z in [('lower', z_lower), ('upper', z_upper)]:
        Ts = np.eye(4); Ts[:3, :3] = R.from_euler('z', yaw).as_matrix()
        Ts[:2, 3] = A[:2, 3] - (Ts[:3, :3] @ P_lio[anchor, :3, 3])[:2]
        Ts[2, 3] = z - P_lio[anchor, 2, 3]
        res_c[lab] = coarse_to_fine(Ts, src_by_ds, [(3.0, 0.4), (1.5, 0.3), (0.7, 0.2), (0.4, 0.2)], '%s/%s' % (label, lab))
    b = max(res_c, key=lambda k: res_c[k][1])
    o = [k for k in res_c if k != b][0]
    Tb = res_c[b][0]
    print('(b) %s: %s floor (inliers at 0.4 m: %.1f%% vs %.1f%% for %s; err/inl %.4f vs %.4f); anchor pose geo %s yaw %.1f deg' % (
        label, b, 100 * res_c[b][1], 100 * res_c[o][1], o, res_c[b][2], res_c[o][2],
        np.round((Tb @ P_lio[anchor])[:3, 3], 3), np.degrees(yaw_of(Tb @ P_lio[anchor]))), flush=True)
    if res_c[b][1] - res_c[o][1] < 0.05:
        print('WARNING: %s: floor seeds have similar inlier ratios' % label, flush=True)
    return Tb


k30 = int(np.searchsorted(tt, tt[0] + 30.0))
if START_FLOORS:
    T_start = segment_floor_seed(0, k30, 0, 'start30s')
else:
    # refine with the first 30 s only (start pose less affected by LIO drift)
    M_start = accumulate(scans, P_lio[:k30], stamps[:k30], voxel=0.1)
    srcs_start = {ds: small_gicp.preprocess_points(M_start, downsampling_resolution=ds, num_threads=NT)[0] for ds in (0.3, 0.2)}
    T_start, frac_start, _ = coarse_to_fine(T_glob, srcs_start, [(1.5, 0.3), (0.7, 0.2), (0.4, 0.2)], 'start30s')
    del srcs_start, M_start
d = inv(T_glob) @ T_start
print('(b) start-segment refinement moved the start by %.3f m / %.2f deg; (%.1fs)' % (
    np.linalg.norm(d[:3, 3]), rot_deg(d), time.time() - tic), flush=True)
if BIDIR:
    kE = int(np.searchsorted(tt, tt[-1] - 30.0))
    T_end = segment_floor_seed(kE, N, N - 1, 'end30s')
del srcs, M_run

# ---------------------------------------------------------------- (c) per-scan refinement
tgt, ttree = small_gicp.preprocess_points(M03, downsampling_resolution=0.2, num_neighbors=20, num_threads=NT)
print('(c) M03 target %d pts' % tgt.size(), flush=True)
MAX_RANGE = 40.0
ALPHA = 0.1   # damping: a correction along an eigen-direction with lambda = ALPHA*lambda_max is halved
LOST_N = 10   # consecutive rejections before a relock attempt (--relock)


def register(k, prior, dists, first=False, relock=False):
    """GICP of scan k against M03 from `prior`. Returns (pose, info row, accepted)."""
    if k == 0:
        D = None; dt = 0.1
    else:
        D = inv(P_lio[k - 1]) @ P_lio[k]
        dt = max((stamps[k] - stamps[k - 1]) * 1e-9, 1e-3)
    p = scan_points_base(scans, k, D, dt)
    r = np.linalg.norm(p - T_bl_laser[:3, 3], axis=1)
    p = p[r < MAX_RANGE]
    src, _ = small_gicp.preprocess_points(p, downsampling_resolution=0.25, num_neighbors=10, num_threads=NT)
    T = prior
    for dist in dists:
        res = small_gicp.align(tgt, src, ttree, T, registration_type='GICP', max_correspondence_distance=dist,
                               num_threads=NT, max_iterations=30)
        T = res.T_target_source
    n = src.size()
    frac = res.num_inliers / max(n, 1)
    dC = inv(prior) @ T
    # Degeneracy-aware update: damp the translation correction (expressed in the body/prior frame,
    # like small_gicp's Hessian) along weakly constrained directions of the GICP Hessian, so that
    # in corridors / along walls the LIO prior carries the along-track motion.
    Htt = res.H[3:, 3:]
    if res.num_inliers > 0 and np.all(np.isfinite(Htt)):
        ev, V = np.linalg.eigh(0.5 * (Htt + Htt.T))
        cond = ev[0] / max(ev[-1], 1e-12)
        w = ev / (ev + ALPHA * ev[-1]) if ev[-1] > 0 else np.zeros(3)
        c = dC[:3, 3]
        dC[:3, 3] = V @ (w * (V.T @ c))
    else:
        cond = 0.0; frac = 0.0
    T = orthonormalize(prior @ dC)   # keep R exactly orthonormal: se3.inv uses the transpose and
                                     # prior @ inv(prior) @ T would double any drift from SO(3) each scan
    dtr, drot = np.linalg.norm(dC[:3, 3]), rot_deg(dC)
    # roll/pitch change: angle between the world vertical seen from the body before / after
    tilt = np.degrees(np.arccos(np.clip(prior[2, :3] @ T[2, :3], -1.0, 1.0)))
    if relock:
        ok = frac >= max(MIN_FRAC, 0.8) and dtr < 4.0 and abs(T[2, 3] - prior[2, 3]) < 1.5 and drot < 20.0
    else:
        ok = frac >= MIN_FRAC and (first or (dtr < 0.3 and drot < 3.0) or (frac >= 0.8 and dtr < 1.5 and drot < 10.0))
    if TILT_GATE is not None and not first and tilt > TILT_GATE:
        ok = False
    if not ok:
        T = prior
    return T, (res.error, res.num_inliers, n, float(ok), dtr, drot, cond), ok


def track(T_init, backward=False):
    """Sequential refinement. T_init: LIO->geo transform at the first processed scan."""
    poses = np.zeros((N, 4, 4)); info = np.zeros((N, 7))
    order = range(N - 1, -1, -1) if backward else range(N)
    T_prev = None; lost = 0; n_relock = 0
    for idx, k in enumerate(order):
        if idx == 0:
            prior = T_init @ P_lio[k]
            T, row, ok = register(k, prior, [2.0, 1.0, 0.5], first=True)
        else:
            if backward:
                prior = T_prev @ inv(inv(P_lio[k]) @ P_lio[k + 1])
            else:
                prior = T_prev @ (inv(P_lio[k - 1]) @ P_lio[k])
            T, row, ok = register(k, prior, [1.0, 0.5])
            if not ok and RELOCK and lost >= LOST_N and lost % 5 == 0:
                T2, row2, ok2 = register(k, prior, [4.0, 2.0, 1.0, 0.5], relock=True)
                if ok2:
                    T, row, ok = T2, row2, ok2; n_relock += 1
                    print('    relock at scan %d (t %.1f s) after %d rejections: jump %.2f m %.1f deg, inliers %.0f%%' % (
                        k, tt[k] - tt[0], lost, row[4], row[5], 100 * row[1] / max(row[2], 1)), flush=True)
        lost = 0 if ok else lost + 1
        poses[k] = T; info[k] = row
        T_prev = T
        if idx % 500 == 0 or idx == N - 1:
            print('    %s%d/%d  %.1fs  pos %s  inl %d/%d  ok %d  corr %.3f m %.2f deg' % (
                'bwd ' if backward else '', k, N, time.time() - tic, np.round(T[:3, 3], 2), row[1], row[2], ok, row[4], row[5]), flush=True)
    return poses, info


poses, info = track(T_start)
P_fwd = poses.copy()
if BIDIR:
    okf = info[:, 3] > 0
    fracf = info[:, 1] / np.maximum(info[:, 2], 1)
    poses_b, info_b = track(T_end, backward=True)
    okb = info_b[:, 3] > 0
    fracb = info_b[:, 1] / np.maximum(info_b[:, 2], 1)
    both = okf & okb
    dfb = np.linalg.norm(poses[:, :3, 3] - poses_b[:, :3, 3], axis=1)
    print('(c) forward accepted %d (%.1f%%), backward accepted %d (%.1f%%), either %d (%.1f%%), both %d' % (
        okf.sum(), 100 * okf.mean(), okb.sum(), 100 * okb.mean(), (okf | okb).sum(), 100 * (okf | okb).mean(), both.sum()))
    if both.any():
        print('    forward vs backward where both accepted: position diff median %.3f m, RMS %.3f, 99%% %.3f, max %.3f (at t %.1f s)' % (
            np.median(dfb[both]), np.sqrt((dfb[both] ** 2).mean()), np.quantile(dfb[both], 0.99), dfb[both].max(),
            tt[np.where(both)[0][dfb[both].argmax()]] - tt[0]))
    use_b = okb & (~okf | (fracb > fracf))
    src_col = np.where(use_b, 1.0, 0.0)
    poses[use_b] = poses_b[use_b]
    info[use_b] = info_b[use_b]
    valid = okf | okb
    # fill what neither pass covers: LIO motion between the accepted ends, residual distributed in time
    k = 0
    while k < N:
        if valid[k]:
            k += 1; continue
        a = k
        while k < N and not valid[k]:
            k += 1
        b = k                                   # invalid scans a..b-1
        if a == 0 and b == N:
            raise SystemExit('no scan accepted')
        if a == 0:                              # no anchor before: dead-reckon backwards from b
            for j in range(a, b):
                poses[j] = poses[b] @ inv(P_lio[b]) @ P_lio[j]
            msg = 'dead-reckoned from the next accepted scan'
        elif b == N:
            for j in range(a, b):
                poses[j] = poses[a - 1] @ inv(P_lio[a - 1]) @ P_lio[j]
            msg = 'dead-reckoned from the previous accepted scan'
        else:
            L = a - 1
            Fb = poses[L] @ inv(P_lio[L]) @ P_lio[b]
            E = inv(Fb) @ poses[b]
            rv, tv = log(E)
            s = (tt[a:b] - tt[L]) / (tt[b] - tt[L])
            Rs, ts = exp_scaled(rv, tv, s)
            for i, j in enumerate(range(a, b)):
                poses[j] = orthonormalize(poses[L] @ inv(P_lio[L]) @ P_lio[j] @ T_from(Rs[i], ts[i]))
            msg = 'LIO closure residual distributed: %.2f m, %.1f deg' % (np.linalg.norm(E[:3, 3]), rot_deg(E))
        info[a:b, 3] = 0.0; src_col[a:b] = 2.0
        if tt[b - 1] - tt[a] >= 1.0:
            Pm = np.einsum('ij,njk->nik', F, poses[[a, b - 1]])
            print('    gap t = %.1f .. %.1f s (%d scans), map xy %s -> %s, path %.1f m: %s' % (
                tt[a] - tt[0], tt[b - 1] - tt[0], b - a, np.round(Pm[0, :2, 3], 1), np.round(Pm[1, :2, 3], 1),
                np.linalg.norm(np.diff(poses[a:b, :3, 3], axis=0), axis=1).sum(), msg))
    info = np.concatenate([info, src_col[:, None]], axis=1)

ok = info[:, 3] > 0
np.savez(out + '_ref_M03.npz', stamps=stamps, poses=poses, info=info)
P_map = np.einsum('ij,njk->nik', F, poses)
np.savez(out + '_ref_map.npz', stamps=stamps, poses=P_map, valid=ok)

# ---------------------------------------------------------------- summary
frac = info[:, 1] / np.maximum(info[:, 2], 1)
print('per-scan: accepted %d/%d (%.1f%%); inlier fraction median %.3f, 5%% %.3f, min %.3f; accepted only: 5%% %.3f, min %.3f' % (
    ok.sum(), N, 100 * ok.mean(), np.median(frac), np.quantile(frac, 0.05), frac.min(), np.quantile(frac[ok], 0.05), frac[ok].min()))
print('corrections (accepted): median %.3f m, 95%% %.3f m, max %.3f m; rot 95%% %.2f deg' % (
    np.median(info[ok, 4]), np.quantile(info[ok, 4], 0.95), info[ok, 4].max(), np.quantile(info[ok, 5], 0.95)))
# rejected stretches
segs = []
k = 0
while k < N:
    if not ok[k]:
        j = k
        while j < N and not ok[j]:
            j += 1
        segs.append((k, j))
        k = j
    else:
        k += 1
long_segs = [(a, b) for a, b in segs if tt[b - 1] - tt[a] >= 2.0]
print('rejected stretches >= 2 s: %d (total rejected time %.1f s)' % (len(long_segs), sum(tt[b - 1] - tt[a] + 0.1 for a, b in segs)))
for a, b in long_segs:
    print('    t = %.1f .. %.1f s (%d scans), at map xy %s -> %s' % (
        tt[a] - tt[0], tt[b - 1] - tt[0], b - a, np.round(P_map[a, :2, 3], 1), np.round(P_map[b - 1, :2, 3], 1)))
print('start (map): x %.3f y %.3f z %.3f yaw %.2f deg; end: %s yaw %.2f deg' % (
    P_map[0, 0, 3], P_map[0, 1, 3], P_map[0, 2, 3], np.degrees(yaw_of(P_map[0])), np.round(P_map[-1, :3, 3], 3), np.degrees(yaw_of(P_map[-1]))))
print('total %.1fs' % (time.time() - tic))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(20, 9), gridspec_kw={'width_ratios': [1.3, 1]})
ax = axes[0]
sub = M03[::25]
ax.scatter(sub[:, 0], sub[:, 1], s=0.2, c='0.75', rasterized=True)
xy = poses[:, :2, 3]
ax.plot(xy[:, 0], xy[:, 1], '-', color='tab:blue', lw=1, label='refined (accepted)')
ax.plot(xy[~ok, 0], xy[~ok, 1], '.', color='tab:red', ms=3,
        label='interpolated LIO (not accepted)' if BIDIR else 'prior kept (rejected)')
ax.plot(xy[0, 0], xy[0, 1], 'go', ms=8, label='start'); ax.plot(xy[-1, 0], xy[-1, 1], 'ks', ms=6, label='end')
ax.set_aspect('equal'); ax.legend(); ax.set_title('%s over M03 (geo frame, top view)' % name)
ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
ax = axes[1]
ax.plot(tt - tt[0], frac, lw=0.7, label='inlier fraction')
ax.plot((tt - tt[0])[~ok], frac[~ok], 'r.', ms=3, label='not accepted')
ax.axhline(MIN_FRAC, color='k', ls=':', lw=0.8)
ax.set_ylim(0, 1.05); ax.set_xlabel('t [s]'); ax.grid(alpha=0.3)
ax2 = ax.twinx(); ax2.plot(tt - tt[0], poses[:, 2, 3], color='tab:green', lw=0.8, label='z (geo)'); ax2.set_ylabel('z [m]')
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc='lower left')
ax.set_title('per-scan registration quality')
plt.tight_layout(); plt.savefig(out + '_gt_check.png', dpi=80)
print('wrote', out + '_ref_M03.npz', out + '_ref_map.npz', out + '_gt_check.png')
