"""Utilities to read selected topics of a rosbag2 sqlite3 bag quickly."""
import sqlite3
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read_topics(db_path, topics, t_start=None, t_end=None):
    """Yield (topic, t_ns, msg) for the given topics, ordered by timestamp."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    rows = cur.execute('SELECT id, name, type FROM topics').fetchall()
    ids = {}
    types = {}
    for tid, name, typ in rows:
        if name in topics:
            ids[tid] = name
            types[tid] = get_message(typ)
    if not ids:
        return
    q = 'SELECT topic_id, timestamp, data FROM messages WHERE topic_id IN (%s)' % ','.join(
        str(i) for i in ids)
    if t_start is not None:
        q += ' AND timestamp >= %d' % t_start
    if t_end is not None:
        q += ' AND timestamp <= %d' % t_end
    q += ' ORDER BY timestamp'
    for tid, ts, data in cur.execute(q):
        yield ids[tid], ts, deserialize_message(data, types[tid])
    con.close()


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
