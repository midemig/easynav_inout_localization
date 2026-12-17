"""Playable copies of the URJC bags of 2026-11-13 for the online runs (run_real.sh):

    python prepare_real_bags.py <~/bagfiles/gps_inout_X> <out dir>

Only the topics EasyNav needs (no cameras), plus the odom -> base_footprint TF those bags lack (one per
/robotnik_base_control/odom message, as tools/urjc_gt/add_odom_tf.py). One zstd MCAP in <out>/, metadata.yaml by
ros2 bag reindex. The copies carry no QoS profiles: play them with config/bench/play_qos.yaml (/tf_static latched).
"""
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract  # noqa: E402,F401  (adds gnss_sim to the path)
from gnss_sim_tools.bagio import _register, read_raw  # noqa: E402
from mcap.writer import CompressionType, Writer  # noqa: E402
from rosbags.typesys import Stores, get_typestore  # noqa: E402

TOPICS = ['/front_laser/points', '/imu/data', '/robotnik_base_control/odom', '/gps/fix', '/tf', '/tf_static']
ODOM = '/robotnik_base_control/odom'

src, out = sys.argv[1], sys.argv[2]
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
store = get_typestore(Stores.ROS2_JAZZY)
TF = store.types['tf2_msgs/msg/TFMessage']
TS = store.types['geometry_msgs/msg/TransformStamped']
Tr = store.types['geometry_msgs/msg/Transform']
V3 = store.types['geometry_msgs/msg/Vector3']
n, ntf = 0, 0
with open(os.path.join(out, os.path.basename(out) + '_0.mcap'), 'wb') as fh:
    w = Writer(fh, compression=CompressionType.ZSTD)
    w.start(profile='ros2', library='bench_eval prepare_real_bags')
    chans, schemas, known, tfdef = {}, {}, set(), None

    def channel(topic, mtype, mdef):
        if topic not in chans:
            if mtype not in schemas:
                schemas[mtype] = w.register_schema(name=mtype, encoding='ros2msg', data=mdef.encode())
            chans[topic] = w.register_channel(topic=topic, message_encoding='cdr', schema_id=schemas[mtype])
        return chans[topic]

    pending = []                       # odom messages seen before the /tf schema is known
    for topic, mtype, mdef, log, data in read_raw(src, topics=TOPICS):
        w.add_message(channel(topic, mtype, mdef), log_time=log, data=data, publish_time=log)
        n += 1
        if topic in ('/tf', '/tf_static') and tfdef is None:
            tfdef = (mtype, mdef)
        if topic == ODOM:
            if mtype not in known:
                _register(store, mtype, mdef)
                known.add(mtype)
            o = store.deserialize_cdr(data, mtype)
            p = o.pose.pose
            tr = TS(header=o.header, child_frame_id=o.child_frame_id,
                    transform=Tr(translation=V3(x=p.position.x, y=p.position.y, z=p.position.z),
                                 rotation=p.orientation))
            pending.append((log + 1000, bytes(store.serialize_cdr(TF(transforms=[tr]), 'tf2_msgs/msg/TFMessage'))))
        if tfdef is not None and pending:
            for lt, d in pending:
                w.add_message(channel('/tf', *tfdef), log_time=lt, data=d, publish_time=lt)
                ntf += 1
            pending = []
    w.finish()
subprocess.run(['ros2', 'bag', 'reindex', out, '-s', 'mcap'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(out, n, 'messages,', ntf, 'odom -> base_footprint transforms added')
