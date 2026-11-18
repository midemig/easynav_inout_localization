"""The URJC GPS bags of 2026-11-13 have no odom -> base_footprint TF (two_floors' bags had it, one
per /robotnik_base_control/odom message, same stamp and pose). Copy a sqlite3 bag and add those
/tf messages (bag time: the odometry's + 1 us), updating metadata.yaml's counts.

usage: python3 -P add_odom_tf.py <bag dir> <out dir>
"""
import shutil
import sqlite3
import sys
from pathlib import Path

import yaml
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message, serialize_message
from tf2_msgs.msg import TFMessage

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=False)
db_src = sorted(src.glob('*.db3'))[0]
shutil.copy(db_src, dst / db_src.name)
meta = yaml.safe_load(open(src / 'metadata.yaml'))
con = sqlite3.connect(str(dst / db_src.name))
ids = dict(con.execute('SELECT name, id FROM topics').fetchall())
rows = []
for ts, data in con.execute('SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp',
                            (ids['/robotnik_base_control/odom'],)):
    o = deserialize_message(data, Odometry)
    tr = TransformStamped()
    tr.header = o.header
    tr.child_frame_id = o.child_frame_id
    p = o.pose.pose
    tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = p.position.x, p.position.y, p.position.z
    tr.transform.rotation = p.orientation
    rows.append((ids['/tf'], ts + 1000, serialize_message(TFMessage(transforms=[tr]))))
con.executemany('INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)', rows)
con.commit()
con.close()
info = meta['rosbag2_bagfile_information']
for t in info['topics_with_message_count']:
    if t['topic_metadata']['name'] == '/tf':
        t['message_count'] += len(rows)
info['message_count'] += len(rows)
for f in info.get('files', []):
    f['message_count'] = info['message_count']
yaml.safe_dump(meta, open(dst / 'metadata.yaml', 'w'), sort_keys=False)
print(f'{dst}: {len(rows)} odom -> base_footprint transforms added')
