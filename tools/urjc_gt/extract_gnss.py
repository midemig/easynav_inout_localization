"""Extract the u-blox receiver's own information (NAV-PVT, NAV-STATUS, NAV-COV, NMEA GSV/GSA/GST)
from a URJC bag (sqlite3) into <out>.npz, one row per epoch, joined on the receiver's i_tow.

  pvt   [t_bag, i_tow, fix_type, flags, num_sv, lat, lon, height, h_acc, v_acc, p_dop, vel_n,
         vel_e, g_speed, s_acc, carrier]                       (m, m/s; lat/lon deg)
  stat  [t_bag, i_tow, gps_fix, flags, fix_stat, ttff, msss]
  cov   [t_bag, i_tow, nn, ne, nd, ee, ed, dd]                (m^2)
  gsv   [t_bag, system, prn, elevation, azimuth, snr]          (one row per satellite in view;
         system 0 GP, 1 GL, 2 GA, 3 GB, 4 GQ, 5 other; snr -1 if not tracked)
  gsa   [t_bag, system, pdop, hdop, vdop, n_used, prn_1..prn_12 (nan: empty)]
  gst   [t_bag, rms, sd_major, sd_minor, orient, sd_lat, sd_lon, sd_alt]
usage: python3 -P extract_gnss.py <bag dir or db3> <out.npz>
"""
import sys
from pathlib import Path
import numpy as np
from bag_tools import read_topics

SYS = {'GP': 0, 'GL': 1, 'GA': 2, 'GB': 3, 'BD': 3, 'GQ': 4}


def num(s, default=np.nan):
    try:
        return float(s)
    except ValueError:
        return default


src, out = Path(sys.argv[1]), sys.argv[2]
db = str(sorted(src.glob('*.db3'))[0]) if src.is_dir() else str(src)
pvt, stat, cov, gsv, gsa, gst = [], [], [], [], [], []
for topic, t, m in read_topics(db, {'/gps/navpvt', '/navstatus', '/navcov', '/nmea'}):
    if topic == '/gps/navpvt':
        pvt.append((t, m.i_tow, m.fix_type, m.flags, m.num_sv, m.lat * 1e-7, m.lon * 1e-7,
                    m.height * 1e-3, m.h_acc * 1e-3, m.v_acc * 1e-3, m.p_dop * 0.01,
                    m.vel_n * 1e-3, m.vel_e * 1e-3, m.g_speed * 1e-3, m.s_acc * 1e-3,
                    (m.flags & 192) >> 6))
    elif topic == '/navstatus':
        stat.append((t, m.i_tow, m.gps_fix, m.flags, m.fix_stat, m.ttff, m.msss))
    elif topic == '/navcov':
        cov.append((t, m.i_tow, m.pos_cov_nn, m.pos_cov_ne, m.pos_cov_nd, m.pos_cov_ee,
                    m.pos_cov_ed, m.pos_cov_dd))
    else:
        s = m.sentence.strip()
        if not s.startswith('$') or len(s) < 7:
            continue
        body = s[1:].split('*')[0].split(',')
        talker, kind = body[0][:2], body[0][2:]
        if kind == 'GSV':
            # $xxGSV,total,num,in_view,(prn,elev,az,snr)x4[,signal]
            f = body[4:]
            for i in range(0, len(f) - 3, 4):
                if f[i] == '':
                    continue
                gsv.append((t, SYS.get(talker, 5), num(f[i]), num(f[i + 1]), num(f[i + 2]),
                            num(f[i + 3], -1.0)))
        elif kind == 'GSA':
            # $xxGSA,mode,fix,12 x prn,pdop,hdop,vdop[,system id]
            used = sum(1 for x in body[3:15] if x != '')
            sysid = SYS.get(talker, 5)
            if len(body) > 18 and body[18] != '':
                sysid = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}.get(int(num(body[18], 0)), 5)
            gsa.append((t, sysid, num(body[15]), num(body[16]), num(body[17]), used,
                        *[num(x) for x in body[3:15]]))
        elif kind == 'GST':
            gst.append((t, *[num(x) for x in body[2:9]]))
A = lambda a, n: np.array(a, dtype=float).reshape(-1, n)  # noqa: E731
np.savez(out, pvt=A(pvt, 16), stat=A(stat, 7), cov=A(cov, 8), gsv=A(gsv, 6), gsa=A(gsa, 18),
         gst=A(gst, 8))
print(f'pvt {len(pvt)} stat {len(stat)} cov {len(cov)} gsv {len(gsv)} gsa {len(gsa)} gst {len(gst)}')
