#!/usr/bin/env python3
"""Prepares a FusionPortable V2 sequence (ROS1 bag, ground truth <seq>.txt) for the GNSS analyses
and the localizers, as the i2Nav ones.

- Ground truth: positions only (TUM with identity orientations), of body_imu (assumed) in a local
  frame that is not the one of the dataset's published maps.
- Orientation (default): LiDAR odometry of the Ouster clouds (VGICP), levelled with the first
  scan's ground and with its yaw tied to the ground truth's positions in a sliding window. The
  INS (/3dm_ins/nav/odom) or the robot's odometry (/unitree/body_odom) can be used instead
  (--orientation ins|unitree: the candidate convention that keeps body_imu's z up and its heading
  at a constant offset from the ground truth's motion); the INS one gave a smeared map.
- Georeference (sequences with GNSS): a robust fit of the RTK epochs of both antennas (fixed, and
  float with a reported deviation under 1 m, weighted by it: the degraded ones do not bias it) to
  the ground truth: rotation and translation of the
  local ENU frame into the ground truth's frame, each antenna's lever arm in body_imu's frame and
  the receivers' lag.
- Fixes for gnss_transitions.py: the left antenna's (/3dm_ins/gnss_left/fix) in the ground
  truth's frame, with their reported deviations and fix types.
- Map: the Ouster clouds at the ground-truth positions and the estimated orientations, with
  viewpoints (for navmap_from_viewpoints).

usage: prepare_fusionportable.py --bag <seq>.bag --gt <seq>.txt --seq <seq> --out <dir>
                                 [--every 3] [--orientation lidar|ins|unitree]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from i2nav_common import MapFrame

# body_imu in ouster00 (bag's /tf_static: ouster00 -> frame_cam00 -> body_imu)
T_O_C = np.array([[0.002338, 0.00448, 0.999987, 0.0488], [-0.999855, 0.016905, 0.002262, 0.0872],
                  [-0.016894, -0.999847, 0.004519, -0.0507], [0, 0, 0, 1]])
T_C_B = np.array([[-0.006033, -0.999861, -0.015568, 0.069308],
                  [0.000905, 0.015563, -0.999878, -0.019229],
                  [0.999981, -0.006046, 0.000811, -0.084857], [0, 0, 0, 1]])
T_C_3DM = np.array([[-0.00315, -0.999695, 0.024512, 0.064698],
                    [-0.005326, 0.024528, 0.999685, 0.054734],
                    [-0.999981, 0.003018, -0.005401, -0.187184], [0, 0, 0, 1]])
T_O_B = T_O_C @ T_C_B
T_B_O = np.linalg.inv(T_O_B)
R_B_3DM = (np.linalg.inv(T_C_B) @ T_C_3DM)[:3, :3]
NED_ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
FRD_FLU = np.diag([1.0, -1.0, -1.0])


def read_bag(bag, orientation):
    gnss = {'left': [], 'right': []}
    info = {'left': [], 'right': []}
    ori, scans = [], []
    topics = {'/3dm_ins/gnss_left/fix', '/3dm_ins/gnss_right/fix', '/3dm_ins/gnss_left/fix_info',
              '/3dm_ins/gnss_right/fix_info', '/os_cloud_node/points',
              {'ins': '/3dm_ins/nav/odom', 'unitree': '/unitree/body_odom'}.get(orientation, '-')}
    with AnyReader([bag]) as r:
        con = [c for c in r.connections if c.topic in topics]
        for c, t, raw in r.messages(connections=con):
            m = r.deserialize(raw, c.msgtype)
            side = 'left' if 'left' in c.topic else 'right'
            if c.topic.endswith('/fix'):
                st = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
                cv = m.position_covariance
                gnss[side].append((st, m.status.status, m.latitude, m.longitude, m.altitude,
                                   cv[0], cv[4], cv[8]))
            elif c.topic.endswith('fix_info'):
                info[side].append((t * 1e-9, m.fix_type, m.num_sv))
            elif c.topic.endswith('odom'):
                q = m.pose.pose.orientation
                ori.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec,
                            q.x, q.y, q.z, q.w))
            else:
                n = m.width * m.height
                a = np.frombuffer(m.data, dtype=np.uint8).reshape(n, m.point_step)
                xyz = a[:, :12].copy().view('<f4').reshape(n, 3).astype(np.float64)
                rng = np.linalg.norm(xyz, axis=1)
                xyz = xyz[np.isfinite(rng) & (rng > 1.5) & (rng < 40.0)]
                key = np.unique(np.floor(xyz / 0.2).astype(np.int32), axis=0, return_index=True)[1]
                scans.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec,
                              xyz[key].astype(np.float32)))
    out = {s: np.array(gnss[s]) for s in gnss}
    for s in info:
        out[s + '_info'] = np.array(info[s])
    return out, np.array(ori), scans


def gt_heading(gt):
    t = gt[:, 0]
    d = np.gradient(gt[:, 1:3], t, axis=0)
    sp = np.hypot(*d.T)
    return np.arctan2(d[:, 1], d[:, 0]), sp


def choose_orientation(ori, gt):
    """Candidate conventions of the orientation source: the one with body_imu's z up and the
    steadiest offset between its heading and the ground truth's direction of motion."""
    hd, sp = gt_heading(gt)
    tq = gt[:, 0]
    mv = sp > 0.3
    q = Rotation.from_quat(ori[:, 1:5])
    best = None
    for name, C, D in (('enu', np.eye(3), np.eye(3)), ('ned', NED_ENU, FRD_FLU),
                       ('ned_flu', NED_ENU, np.eye(3)), ('enu_frd', np.eye(3), FRD_FLU)):
        Rs = C @ q.as_matrix() @ D @ R_B_3DM.T  # world <- body_imu (3dm frame = INS child)
        k = np.searchsorted(ori[:, 0], tq[mv]).clip(0, len(ori) - 1)
        Rk = Rs[k]
        up = Rk[:, 2, 2]
        for ax, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
            h = np.arctan2(sign * Rk[:, 1, ax], sign * Rk[:, 0, ax])
            off = np.angle(np.exp(1j * (hd[mv] - h)))
            mean = np.angle(np.mean(np.exp(1j * off)))
            disp = np.median(np.abs(np.angle(np.exp(1j * (off - mean)))))
            score = disp + (0 if np.median(up) > 0.95 else 10)
            if best is None or score < best[0]:
                best = (score, name, C, D, mean, ax, sign, float(np.median(up)))
    score, name, C, D, off, ax, sign, up = best
    print(f'orientation: {name}, forward axis {"-" if sign < 0 else "+"}{"xy"[ax]}, yaw offset '
          f'{math.degrees(off):.1f} deg, median |heading - motion| {math.degrees(score):.1f} deg, '
          f'median up {up:.3f}')
    Rz = Rotation.from_euler('z', off).as_matrix()
    R_wb = Rz @ C @ q.as_matrix() @ D @ R_B_3DM.T
    return R_wb, dict(convention=name, yaw_offset_deg=math.degrees(off),
                      heading_residual_deg=math.degrees(score))


def fit_georef(g, gt, mf):
    """ENU -> ground-truth frame (yaw, t), levers of both antennas in body_imu's frame (x, y), lag:
    RTK epochs only (fixed, and float under 1 m), with the heading from the ground truth's motion."""
    hd, sp = gt_heading(gt)
    obs = []
    for ai, side in enumerate(('left', 'right')):
        a = g[side]
        inf = g[side + '_info']
        n = min(len(a), len(inf))
        a, inf = a[:n], inf[:n]
        sg = np.sqrt(a[:, 5])
        fixed = (inf[:, 1] == 6) | ((inf[:, 1] == 5) & (sg < 1.0))
        enu = mf.from_geo(a[:, 2], a[:, 3], a[:, 4])
        for k in np.nonzero(fixed)[0]:
            obs.append((a[k, 0], enu[k, 0], enu[k, 1], ai, max(sg[k], 0.1), inf[k, 1]))
    obs = np.array(obs)
    tq = obs[:, 0]
    keep = (tq > gt[0, 0] + 1) & (tq < gt[-1, 0] - 1)
    obs = obs[keep]
    print(f'georeference: {int((obs[:, 5] == 6).sum())} RTK-fixed and {int((obs[:, 5] == 5).sum())} '
          f'RTK-float epochs (sigma < 1 m)')
    hd_u = np.unwrap(hd)

    def resid(p):
        th, tx, ty, lag, lx0, ly0, lx1, ly1 = p
        t = obs[:, 0] + lag
        bx = np.interp(t, gt[:, 0], gt[:, 1])
        by = np.interp(t, gt[:, 0], gt[:, 2])
        h = np.interp(t, gt[:, 0], hd_u)
        lx = np.where(obs[:, 3] == 0, lx0, lx1)
        ly = np.where(obs[:, 3] == 0, ly0, ly1)
        ax = bx + np.cos(h) * lx - np.sin(h) * ly
        ay = by + np.sin(h) * lx + np.cos(h) * ly
        c, s = math.cos(th), math.sin(th)
        px = c * obs[:, 1] - s * obs[:, 2] + tx
        py = s * obs[:, 1] + c * obs[:, 2] + ty
        return np.r_[(px - ax) / obs[:, 4], (py - ay) / obs[:, 4]]

    # initial yaw: align the displacements
    best = None
    for th0 in np.radians(np.arange(0, 360, 30)):
        c, s = math.cos(th0), math.sin(th0)
        p0x = c * obs[:, 1] - s * obs[:, 2]
        p0y = s * obs[:, 1] + c * obs[:, 2]
        bx = np.interp(obs[:, 0], gt[:, 0], gt[:, 1])
        by = np.interp(obs[:, 0], gt[:, 0], gt[:, 2])
        x0 = [th0, np.median(bx - p0x), np.median(by - p0y), 0, 0, 0, 0, 0]
        r = least_squares(resid, x0, loss='soft_l1', f_scale=2.0)
        if best is None or r.cost < best.cost:
            best = r
    res = best.fun.reshape(2, -1) * obs[:, 4]
    e = np.hypot(*res)
    th, tx, ty, lag, lx0, ly0, lx1, ly1 = best.x
    print(f'  yaw {math.degrees(th):.2f} deg, t ({tx:.2f}, {ty:.2f}), lag {lag:+.2f} s, '
          f'levers L ({lx0:.2f}, {ly0:.2f}) R ({lx1:.2f}, {ly1:.2f}), residual median '
          f'{np.median(e):.3f} m, p95 {np.percentile(e, 95):.3f} m')
    return dict(yaw=float(th), t=[float(tx), float(ty)], lag=float(lag),
                lever_left=[float(lx0), float(ly0)], lever_right=[float(lx1), float(ly1)],
                rtk_fixed=int((obs[:, 5] == 6).sum()), rtk_float=int((obs[:, 5] == 5).sum()),
                residual_median=float(np.median(e)),
                residual_p95=float(np.percentile(e, 95)))


def lidar_orientation(scans, gt):
    """Orientation of body_imu from LiDAR odometry (VGICP scan-to-local-map, constant-velocity
    guess, first scan levelled with its ground plane), its yaw tied to the ground truth: in a
    sliding window of +-40 s, a 2D rigid fit of the odometry's positions to the ground truth's
    (removes the odometry's yaw drift)."""
    import small_gicp
    p0 = scans[0][1].astype(np.float64)
    gp = p0[(p0[:, 2] < -0.8) & (np.linalg.norm(p0[:, :2], axis=1) < 15)]
    c = gp.mean(0)
    n = np.linalg.svd(gp - c)[2][2]
    n = n if n[2] > 0 else -n
    lev = Rotation.align_vectors([[0, 0, 1]], [n])[0].as_matrix()
    vm = small_gicp.GaussianVoxelMap(1.0)
    vm.set_lru(horizon=100, clear_cycle=10)
    T = np.eye(4)
    T[:3, :3] = lev
    poses = []
    for k, (ts_, xyz) in enumerate(scans):
        src, _ = small_gicp.preprocess_points(xyz.astype(np.float64), downsampling_resolution=0.3,
                                             num_neighbors=10, num_threads=8)
        if k == 0:
            Tk = T
        else:
            guess = poses[-1] @ (np.linalg.inv(poses[-2]) @ poses[-1]) if k > 1 else poses[-1]
            res = small_gicp.align(vm, src, guess, max_correspondence_distance=1.0,
                                   num_threads=8, max_iterations=30)
            Tk = res.T_target_source
        vm.insert(src, Tk)
        poses.append(Tk)
    st = np.array([s_[0] for s_ in scans])
    Tb = np.array(poses) @ T_O_B                # body_imu in the odometry frame
    inside = (st > gt[0, 0]) & (st < gt[-1, 0])
    gxy = np.stack([np.interp(st, gt[:, 0], gt[:, j]) for j in (1, 2)], 1)
    oxy = Tb[:, :2, 3]

    def fit(m):
        A, B = oxy[m], gxy[m]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        Rm = Vt.T @ U.T
        if np.linalg.det(Rm) < 0:
            Vt[1] *= -1
            Rm = Vt.T @ U.T
        return math.atan2(Rm[1, 0], Rm[0, 0]), Rm, cb - Rm @ ca

    yaw_g, Rg, tg_ = fit(inside)
    r = np.linalg.norm(oxy[inside] @ Rg.T + tg_ - gxy[inside], axis=1)
    yaw = np.full(len(st), yaw_g)
    for i in range(len(st)):
        w = inside & (np.abs(st - st[i]) < 40)
        if w.sum() > 50 and np.ptp(gxy[w], axis=0).max() > 5:
            yaw[i] = fit(w)[0]
    yaw = np.unwrap(yaw)
    k = 25
    yaw = np.convolve(np.pad(yaw, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid')
    R_wb = np.array([Rotation.from_euler('z', y).as_matrix() @ T_[:3, :3] for y, T_ in zip(yaw, Tb)])
    print(f'lidar odometry: {len(st)} scans, global 2D fit to the ground truth: residual median '
          f'{np.median(r):.2f} m, p95 {np.percentile(r, 95):.2f} m; windowed yaw correction '
          f'{math.degrees(np.ptp(yaw)):.1f} deg peak to peak')
    return st, R_wb, dict(convention='lidar odometry (VGICP), yaw tied to the ground truth',
                          global_fit_residual_median=float(np.median(r)),
                          global_fit_residual_p95=float(np.percentile(r, 95)),
                          yaw_correction_ptp_deg=float(math.degrees(np.ptp(yaw))))


def write_viewpoints_pcd(path, pts, vps):
    data = np.concatenate([pts, vps], axis=1).astype(np.float32)
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
           'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
           'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(data), len(data)))
    with open(path, 'wb') as f:
        f.write(hdr.encode())
        f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, type=Path)
    ap.add_argument('--gt', required=True, type=Path)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--orientation', default='lidar', choices=('lidar', 'ins', 'unitree'))
    args = ap.parse_args()
    out = args.out / args.seq
    out.mkdir(parents=True, exist_ok=True)
    gt = np.loadtxt(args.gt)
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
    g, ori, scans = read_bag(args.bag, args.orientation)
    print(f'{args.seq}: {len(gt)} ground-truth poses, {len(ori)} orientations, {len(scans)} scans, '
          f'GNSS {len(g["left"])}/{len(g["right"])} fixes')
    if args.orientation == 'lidar':
        ori_t, R_wb, ori_meta = lidar_orientation(scans, gt)
    else:
        R_wb, ori_meta = choose_orientation(ori, gt)
        ori_t = ori[:, 0]

    # Ground truth with orientation (TUM), base = body_imu
    k = np.searchsorted(ori_t, gt[:, 0]).clip(0, len(ori_t) - 1)
    q_gt = Rotation.from_matrix(R_wb[k]).as_quat()
    tum = np.column_stack([gt[:, :4], q_gt])
    np.savetxt(out / f'{args.seq}_gt.tum', tum, fmt='%.6f',
               header='t(unix) x y z qx qy qz qw: body_imu in the ground truth frame '
                      '(positions: dataset; orientation: ' + args.orientation + ')')

    meta = dict(seq=args.seq, orientation=ori_meta, gt_note=(
        'FusionPortable V2 ground truth (positions only; orientation from '
        + {'ins': 'the 3DM-GQ7 INS', 'unitree': 'the Unitree odometry',
           'lidar': 'LiDAR odometry tied to the ground truth'}[args.orientation] + ')'))
    if len(g['left']):
        a = g['left']
        good = g['left_info'][:min(len(a), len(g['left_info'])), 1] == 6
        i0 = np.nonzero(good)[0][0]
        mf = MapFrame(a[i0, 2], a[i0, 3], a[i0, 4])
        geo = fit_georef(g, gt, mf)
        meta.update(georef=geo, enu_origin=[float(a[i0, 2]), float(a[i0, 3]), float(a[i0, 4])])
        enu = mf.from_geo(a[:, 2], a[:, 3], a[:, 4])
        c, s = math.cos(geo['yaw']), math.sin(geo['yaw'])
        xy = np.stack([c * enu[:, 0] - s * enu[:, 1] + geo['t'][0],
                       s * enu[:, 0] + c * enu[:, 1] + geo['t'][1]], 1)
        n = min(len(a), len(g['left_info']))
        fix_type = np.full(len(a), -1)
        fix_type[:n] = g['left_info'][:n, 1]
        sig = np.sqrt(a[:, [5, 6]])
        bad = (a[:, 1] < 0) | (fix_type >= 2) & (fix_type <= 4) | (sig.max(1) > 30)
        xy[bad] = np.nan
        # sig along ENU e, n -> rotated by yaw: isotropic in practice (same in E and N)
        np.savez(out / 'gnss_eval.npz', gt_t=gt[:, 0], gt_xyz=gt[:, 1:4], fix_t=a[:, 0],
                 fix_xy=xy, sig=sig, fix_type=fix_type, odom=np.zeros((0, 4)))
        meta.update(receiver='MicroStrain 3DM-GQ7 (left antenna)',
                    lever=[*geo['lever_left'], 0.0], map=f'{args.seq}_map.pcd')
        np.savez(out / 'gnss_raw.npz', **{k_: v for k_, v in g.items()})

    # Map: clouds at the ground-truth positions and the estimated orientations
    pts, vps = [], []
    for ts_, xyz in scans[::args.every]:
        if ts_ < gt[0, 0] or ts_ > gt[-1, 0]:
            continue
        p = np.array([np.interp(ts_, gt[:, 0], gt[:, j]) for j in (1, 2, 3)])
        Rw = R_wb[np.searchsorted(ori_t, ts_).clip(0, len(ori_t) - 1)]
        Tb = T_B_O
        pb = xyz.astype(np.float64) @ Tb[:3, :3].T + Tb[:3, 3]
        pw = pb @ Rw.T + p
        vp = Rw @ Tb[:3, 3] + p
        pts.append(pw.astype(np.float32))
        vps.append(np.tile(vp, (len(pw), 1)).astype(np.float32))
    pts, vps = np.concatenate(pts), np.concatenate(vps)
    key = np.unique(np.floor(pts / 0.1).astype(np.int64), axis=0, return_index=True)[1]
    pts, vps = pts[key], vps[key]
    write_viewpoints_pcd(out / f'{args.seq}_viewpoints.pcd', pts, vps)
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\n'
           'TYPE F F F\nCOUNT 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\n'
           'DATA binary\n' % (len(pts), len(pts)))
    with open(out / f'{args.seq}_map.pcd', 'wb') as f:
        f.write(hdr.encode())
        f.write(pts.astype(np.float32).tobytes())
    print(f'map: {len(pts)} points (0.1 m)')
    meta.setdefault('lever', [0.0, 0.0, 0.0])
    meta.setdefault('receiver', 'none')
    meta.setdefault('map', f'{args.seq}_map.pcd')
    with open(out / 'gnss_eval.yaml', 'w') as f:
        yaml.safe_dump(meta, f, sort_keys=False)


if __name__ == '__main__':
    main()
