#!/usr/bin/env python3
"""Prepares an M2DGR-plus sequence (converted with ros1_to_ros2_subset.py, profile m2dgr_plus)
for the GNSS analyses, as the i2Nav ones:

- The ground truth (TUM, local frame) is the LiDAR's pose (the sharpest map among the candidate
  extrinsics); base_footprint is below it (the LiDAR's height above the floor, from the clouds).
- Georeference: a robust 2D fit of the ground truth to the F9P fixes (receiver_pvt), estimating
  at the same time the antenna's position in the LiDAR's frame (not calibrated in the dataset).
  The fixes are the only absolute reference: the fit takes their mean bias.
- Fixes: receiver_pvt (time from the GNSS week and time of week, h_acc as sigma).
- Satellites: elevation and azimuth of every tracked GPS, Galileo and BeiDou (MEO/IGSO)
  satellite at every epoch (broadcast ephemeris), with its C/N0.
- Map: the LiDAR clouds at the ground-truth poses, with viewpoints (for navmap_from_viewpoints).

usage: prepare_m2dgr_plus.py --bag <ros2 bag> --gt <seq>.txt --seq <seq> --out <dir>
"""

import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation, Slerp

from i2nav_common import MapFrame, R_to_quat_xyzw, gps_to_unix

MU_GPS = 3.9860050e14
MU = 3.9860044180e14
OMG_E = 7.2921151467e-5
SYS = [('G', 1, 32), ('R', 33, 59), ('E', 60, 97), ('C', 98, 160)]


def satsys(sat):
    for s, a, b in SYS:
        if a <= sat <= b:
            return s, sat - a + 1
    return '?', 0


def kepler_pos(e, t_gps):
    """ECEF position of a GPS/Galileo/BeiDou satellite from its broadcast ephemeris (GPS-style
    model; BeiDou GEO satellites are left out by the caller)."""
    s, prn = satsys(e['sat'])
    mu = MU_GPS if s == 'G' else MU
    tk = t_gps - e['toe']
    tk = (tk + 302400) % 604800 - 302400
    A = e['A']
    n = math.sqrt(mu / A**3) + e['delta_n']
    M = e['M0'] + n * tk
    E = M
    for _ in range(30):
        E = M + e['e'] * math.sin(E)
    v = math.atan2(math.sqrt(1 - e['e']**2) * math.sin(E), math.cos(E) - e['e'])
    phi = v + e['omg']
    du = e['cus'] * math.sin(2 * phi) + e['cuc'] * math.cos(2 * phi)
    dr = e['crs'] * math.sin(2 * phi) + e['crc'] * math.cos(2 * phi)
    di = e['cis'] * math.sin(2 * phi) + e['cic'] * math.cos(2 * phi)
    u = phi + du
    r = A * (1 - e['e'] * math.cos(E)) + dr
    i = e['i0'] + e['i_dot'] * tk + di
    x, y = r * math.cos(u), r * math.sin(u)
    O = e['OMG0'] + (e['OMG_dot'] - OMG_E) * tk - OMG_E * e['toe']
    return np.array([x * math.cos(O) - y * math.cos(i) * math.sin(O),
                     x * math.sin(O) + y * math.cos(i) * math.cos(O),
                     y * math.sin(i)])


def geodetic_to_ecef(lat, lon, h):
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    la, lo = math.radians(lat), math.radians(lon)
    N = a / math.sqrt(1 - e2 * math.sin(la)**2)
    return np.array([(N + h) * math.cos(la) * math.cos(lo), (N + h) * math.cos(la) * math.sin(lo),
                     (N * (1 - e2) + h) * math.sin(la)])


def enu_rot(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([[-math.sin(lo), math.cos(lo), 0],
                     [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
                     [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])


def gtime(m):
    return m.week * 604800 + m.tow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, type=Path)
    ap.add_argument('--gt', required=True, type=Path)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--every', type=int, default=2)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    seq = args.seq

    gt = np.loadtxt(args.gt)
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
    sl = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))

    def pose(t):
        t = np.clip(t, gt[0, 0], gt[-1, 0])
        return sl(t), np.stack([np.interp(t, gt[:, 0], gt[:, k]) for k in (1, 2, 3)], -1)

    pvt, meas, ephem, clouds = [], [], {}, []
    with AnyReader([args.bag]) as r:
        conns = {c.topic: c for c in r.connections}
        for c, ts, d in r.messages(connections=[conns['/ublox_driver/receiver_pvt']]):
            m = r.deserialize(d, c.msgtype)
            if m.valid_fix:
                pvt.append((gtime(m.time), m.latitude, m.longitude, m.altitude, m.h_acc, m.num_sv,
                            m.p_dop))
        for c, ts, d in r.messages(connections=[conns['/ublox_driver/ephem']]):
            m = r.deserialize(d, c.msgtype)
            ephem.setdefault(m.sat, []).append(dict(
                sat=m.sat, toe=gtime(m.toe) % 604800, A=m.A, e=m.e, i0=m.i0, omg=m.omg,
                OMG0=m.OMG0, M0=m.M0, delta_n=m.delta_n, OMG_dot=m.OMG_dot, i_dot=m.i_dot,
                cuc=m.cuc, cus=m.cus, crc=m.crc, crs=m.crs, cic=m.cic, cis=m.cis,
                week=m.week, toe_full=gtime(m.toe), af0=m.af0, af1=m.af1,
                toc=gtime(m.toc) % 604800))
        for c, ts, d in r.messages(connections=[conns['/ublox_driver/range_meas']]):
            m = r.deserialize(d, c.msgtype)
            for o in m.meas:
                cn0 = float(o.CN0[0]) if len(o.CN0) else float('nan')
                psr = float(o.psr[0]) if len(o.psr) else float('nan')
                meas.append((gtime(o.time), o.sat, cn0, psr))
        for k, (c, ts, d) in enumerate(r.messages(connections=[conns['/points']])):
            if k % args.every:
                continue
            m = r.deserialize(d, c.msgtype)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if t < gt[0, 0] or t > gt[-1, 0]:
                continue
            a = np.frombuffer(bytes(m.data), dtype=np.float32).reshape(
                -1, m.point_step // 4)[:, :3].astype(np.float64)
            a = a[np.isfinite(a).all(1)]
            rr = np.linalg.norm(a, axis=1)
            clouds.append((t, a[(rr > 1.0) & (rr < 40.0)]))
    pvt = np.array(pvt)
    week = int(pvt[0, 0] // 604800)
    t_fix = gps_to_unix(0, pvt[:, 0])
    print(f'{seq}: {len(pvt)} fixes, {len(meas)} satellite observations, {len(ephem)} '
          f'satellites with ephemeris, {len(clouds)} clouds')

    # The LiDAR's height above the floor: the floor below it in the clouds (robust over many)
    floors = [np.percentile(a[np.hypot(a[:, 0], a[:, 1]) < 6, 2], 3) for _, a in clouds[::10]
              if (np.hypot(a[:, 0], a[:, 1]) < 6).sum() > 100]
    h_lidar = -float(np.median(floors))
    print(f'LiDAR {h_lidar:.2f} m above the floor')

    # Georeference with the antenna's offset (x, y in the LiDAR's frame) estimated too
    # Only the good fixes (open sky): indoors they are metres off
    ok = (t_fix > gt[0, 0]) & (t_fix < gt[-1, 0]) & (pvt[:, 4] < 1.5)
    Rb, pb = pose(t_fix[ok])
    g = pvt[ok]
    mf0 = MapFrame(g[0, 1], g[0, 2], g[0, 3])
    meas_xy = mf0.from_geo(g[:, 1], g[:, 2], g[:, 3])[:, :2]
    Rbm = Rb.as_matrix()[:, :2, :2]
    inl = np.ones(len(g), bool)
    best = None
    for _ in range(15):
        res_best = None
        for yaw in np.radians(np.arange(-180, 180, 0.25)):
            Rz = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            # meas = Rz (p + Rb l) + t  ->  linear in (t, l)
            A = np.zeros((2 * inl.sum(), 4))
            A[0::2, 0] = 1
            A[1::2, 1] = 1
            M = np.einsum('ij,njk->nik', Rz, Rbm[inl])
            A[0::2, 2:] = M[:, 0, :]
            A[1::2, 2:] = M[:, 1, :]
            b = (meas_xy[inl] - pb[inl, :2] @ Rz.T).reshape(-1)
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
            cost = np.median(np.abs(A @ x - b))
            if res_best is None or cost < res_best[0]:
                res_best = (cost, yaw, x)
        _, yaw, x = res_best
        Rz = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        pred = pb[:, :2] @ Rz.T + np.einsum('ij,njk,k->ni', Rz, Rbm, x[2:]) + x[:2]
        res = np.hypot(*(pred - meas_xy).T)
        new = res < max(2.5 * np.median(res[inl]), 0.3)
        best = (yaw, x, res, inl)
        if (new == inl).all():
            break
        inl = new
    yaw, x, res, inl = best
    lever = np.array([x[2], x[3], 0.0])
    print(f'georeference: yaw {math.degrees(yaw):.2f} deg, antenna at ({x[2]:+.2f}, {x[3]:+.2f})'
          f' m in the LiDAR frame, RMS {np.sqrt((res[inl]**2).mean()):.2f} m on {inl.sum()} of '
          f'{len(inl)} fixes (circular: the fixes are also what is evaluated)')
    # Map frame: UTM-aligned at the fit's origin (ground truth's origin), floor of the start at 0
    lat0, lon0, _ = mf0.to_geo(np.array([x[0], x[1], 0.0]))
    z_alt = float(np.median(g[inl, 3] - pb[inl, 2]))
    # the antenna is taken at the LiDAR's height: the floor of the start is the map's z = 0
    mf = MapFrame(float(lat0), float(lon0), z_alt + gt[0, 3] - h_lidar)
    shift = mf.from_geo(*mf0.to_geo(np.array([x[0], x[1], 0.0])))[:2]   # ~0
    Rz3 = Rotation.from_euler('z', yaw)
    R_all = Rz3 * Rotation.from_quat(gt[:, 4:8])
    p_all = Rz3.apply(gt[:, 1:4]) + np.r_[shift, 0.0]
    p_all[:, 2] = gt[:, 3] - gt[0, 3]    # base_footprint (h below the LiDAR), start floor at 0
    q_all = R_to_quat_xyzw(R_all.as_matrix())
    with open(out / f'{seq}_gt_map.tum', 'w') as f:
        f.write('# t(unix) x y z qx qy qz qw: base_footprint (below the LiDAR) in the map frame\n')
        for k in range(len(gt)):
            f.write(f'{gt[k, 0]:.6f} ' + ' '.join(f'{v:.4f}' for v in p_all[k]) + ' ' +
                    ' '.join(f'{v:.7f}' for v in q_all[k]) + '\n')
    lever_bf = np.array([lever[0], lever[1], h_lidar])   # antenna ~ at the LiDAR's height
    yaml.safe_dump(dict(sequence=seq, latitude_origin=float(mf.lat0),
                        longitude_origin=float(mf.lon0), altitude_origin=float(mf.alt0),
                        gps_week=week, ned_to_map_yaw_deg=float(math.degrees(yaw)),
                        fit_rms_m=float(np.sqrt((res[inl]**2).mean())), fit_fixes=int(inl.sum()),
                        georeference='fit to the F9P fixes themselves (no independent '
                                     'absolute reference in the dataset)',
                        lidar_height=h_lidar, antenna_in_base_footprint=lever_bf.tolist()),
                   open(out / f'{seq}_georef.yaml', 'w'), sort_keys=False)
    np.savez(out / f'{seq}_fixes.npz', t=t_fix, lat=pvt[:, 1], lon=pvt[:, 2], alt=pvt[:, 3],
             sigma=pvt[:, 4], num_sv=pvt[:, 5], pdop=pvt[:, 6])

    # Satellites: elevation and azimuth at every epoch, with the C/N0
    meas = np.array(meas)
    eph_t = {s: np.array([e['toe_full'] for e in v]) for s, v in ephem.items()}
    sat_rows = []
    fix_t = pvt[:, 0]
    for tg, sat, cn0, psr in meas:
        sat = int(sat)
        s, prn = satsys(sat)
        if s not in 'GEC' or sat not in ephem or (s == 'C' and (prn <= 5 or prn >= 59)):
            continue
        k = int(np.argmin(np.abs(eph_t[sat] - tg)))
        e = dict(ephem[sat][k])
        if s == 'C':
            # gnss_comm keeps BeiDou's toe/toc in GPS time; the orbit needs them in BeiDou time
            e['toe'] -= 14.0
            e['toc'] -= 14.0
        if abs(eph_t[sat][k] - tg) > 7200:
            continue
        j = int(np.argmin(np.abs(fix_t - tg)))
        if abs(fix_t[j] - tg) > 1.5:
            continue
        rx = geodetic_to_ecef(pvt[j, 1], pvt[j, 2], pvt[j, 3])
        tsv = tg % 604800 - (14.0 if s == 'C' else 0.0)   # BeiDou time
        sv = kepler_pos(e, tsv)
        # Earth rotation during the signal's flight
        tau = np.linalg.norm(sv - rx) / 299792458.0
        th = OMG_E * tau
        sv = np.array([math.cos(th) * sv[0] + math.sin(th) * sv[1],
                       -math.sin(th) * sv[0] + math.cos(th) * sv[1], sv[2]])
        enu = enu_rot(pvt[j, 1], pvt[j, 2]) @ (sv - rx)
        el = math.degrees(math.atan2(enu[2], math.hypot(enu[0], enu[1])))
        az = (math.degrees(math.atan2(enu[0], enu[1])) + 360) % 360
        # Pseudorange minus the geometric range and the satellite's clock: what is left is the
        # receiver's clock (common to the epoch) and the errors (to validate the orbits)
        dts = e['af0'] + e['af1'] * (((tsv - e['toc']) + 302400) % 604800 - 302400)
        res_psr = psr - (np.linalg.norm(sv - rx) - 299792458.0 * dts)
        sat_rows.append((gps_to_unix(0, tg), sat, ord(s), prn, cn0, el, az, res_psr, tg))
    sat_rows = np.array(sat_rows)
    np.save(out / f'{seq}_satellites.npy', sat_rows)
    print(f'{len(sat_rows)} satellite observations with elevation/azimuth '
          f'(elevation range {sat_rows[:, 5].min():.0f}..{sat_rows[:, 5].max():.0f} deg)')

    # Map cloud with viewpoints (the LiDAR at each cloud), thinned per voxel and viewpoint cell
    keys, pts, vps = [], [], []
    for t, a in clouds:
        R, p = pose(np.array([t]))
        pw = R.apply(a) + p
        pw = Rz3.apply(pw) + np.r_[shift, 0.0]
        pw[:, 2] += h_lidar - gt[0, 3]
        vp = Rz3.apply(p)[0] + np.r_[shift, 0.0]
        vp[2] = p[0, 2] - gt[0, 3] + h_lidar
        ik = np.floor(pw / 0.1).astype(np.int64)
        vk = np.floor(vp[:2] / 4.0).astype(np.int64)
        keys.append(((ik[:, 0] & 0x1FFFFF) << 43) | ((ik[:, 1] & 0x1FFFFF) << 22) |
                    ((ik[:, 2] & 0x3FFF) << 8) | (((vk[0] & 0xF) << 4) | (vk[1] & 0xF)))
        pts.append(pw.astype(np.float32))
        vps.append(np.tile(vp.astype(np.float32), (len(pw), 1)))
    keys, pts, vps = np.concatenate(keys), np.concatenate(pts), np.concatenate(vps)
    _, idx = np.unique(keys, return_index=True)
    pts, vps = pts[idx], vps[idx]
    n = len(pts)
    rec = np.empty(n, dtype=[(f, '<f4') for f in ('x', 'y', 'z', 'vp_x', 'vp_y', 'vp_z')])
    rec['x'], rec['y'], rec['z'] = pts.T
    rec['vp_x'], rec['vp_y'], rec['vp_z'] = vps.T
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
           'FIELDS x y z vp_x vp_y vp_z\nSIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\n'
           f'WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n')
    with open(out / f'{seq}_viewpoints.pcd', 'wb') as f:
        f.write(hdr.encode())
        f.write(rec.tobytes())
    print(f'map cloud: {n} points -> {out / f"{seq}_viewpoints.pcd"}')


if __name__ == '__main__':
    main()
