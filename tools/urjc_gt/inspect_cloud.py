import sys
import numpy as np
from bag_tools import read_topics, stamp_ns
from sensor_msgs_py import point_cloud2 as pc2
db = sys.argv[1]
n = 0
prev = None
for topic, t, m in read_topics(db, {'/front_laser/points'}):
    if n == 0:
        print('frame', m.header.frame_id, 'h', m.height, 'w', m.width, 'fields', [(f.name, f.datatype, f.offset) for f in m.fields], 'point_step', m.point_step, 'dense', m.is_dense)
    if n < 5 or n % 1000 == 0:
        arr = pc2.read_points_numpy(m, field_names=['x', 'y', 'z'], skip_nans=True)
        r = np.linalg.norm(arr, axis=1)
        print('n=%d stamp-bag %.1f ms, pts %d, range %.2f..%.2f, z %.2f..%.2f' % (n, (stamp_ns(m.header) - t) * 1e-6, len(arr), r.min(), r.max(), arr[:, 2].min(), arr[:, 2].max()))
    n += 1
    if n > 3000: break
print('total', n)
