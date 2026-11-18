import sys
import numpy as np
from bag_tools import read_topics, stamp_ns
from sensor_msgs_py import point_cloud2 as pc2
db = sys.argv[1]
n = 0
for topic, t, m in read_topics(db, {'/front_laser/points'}):
    a = pc2.read_points(m, field_names=['x', 'y', 'z', 'ring', 'timestamp'], skip_nans=False)
    ts = a['timestamp']; ring = a['ring']
    ok = np.isfinite(a['x'])
    print('stamp %.6f  ts min %.6f max %.6f  span %.4f  rings %d..%d  valid %d/%d' % (
        stamp_ns(m.header) * 1e-9, ts[ok].min(), ts[ok].max(), ts[ok].max() - ts[ok].min(), ring.min(), ring.max(), ok.sum(), len(ok)))
    # azimuth vs time
    az = np.arctan2(a['y'][ok], a['x'][ok])
    tt = ts[ok] - ts[ok].min()
    order = np.argsort(tt)
    print('   az at t=0..: ', np.degrees(az[order][:3]), ' at end ', np.degrees(az[order][-3:]))
    n += 1
    if n > 2: break
