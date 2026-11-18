import sys, collections, math
import numpy as np
from bag_tools import read_topics, stamp_ns

db = sys.argv[1]
frames = collections.Counter()
static = []
for topic, t, msg in read_topics(db, {'/tf', '/tf_static'}):
    for tr in msg.transforms:
        if topic == '/tf_static':
            static.append((tr.header.frame_id, tr.child_frame_id,
                           tr.transform.translation.x, tr.transform.translation.y,
                           tr.transform.translation.z, tr.transform.rotation.x,
                           tr.transform.rotation.y, tr.transform.rotation.z, tr.transform.rotation.w))
        else:
            frames[(tr.header.frame_id, tr.child_frame_id)] += 1
print('TF dynamic:', frames)
print('TF static:')
for s in static:
    print('  %s -> %s  t=(%.3f %.3f %.3f) q=(%.3f %.3f %.3f %.3f)' % s)

gps = []
for topic, t, msg in read_topics(db, {'/gps/fix'}):
    gps.append((t, stamp_ns(msg.header), msg.status.status, msg.status.service, msg.latitude, msg.longitude,
                msg.altitude, msg.position_covariance[0], msg.position_covariance[4],
                msg.position_covariance[8], msg.position_covariance_type, msg.header.frame_id))
g = np.array([x[:11] for x in gps], dtype=float)
print('GPS n=', len(g), 'frame', gps[0][-1])
print('status values', collections.Counter(g[:, 2].astype(int)))
print('cov type', collections.Counter(g[:, 10].astype(int)))
t0 = g[0, 0]
for row in g[::10]:
    print('t=%6.1f st=%d lat=%.7f lon=%.7f alt=%.2f sx=%.2f sy=%.2f sz=%.2f' % (
        (row[0] - t0) * 1e-9, row[2], row[4], row[5], row[6], math.sqrt(max(row[7], 0)),
        math.sqrt(max(row[8], 0)), math.sqrt(max(row[9], 0))))
