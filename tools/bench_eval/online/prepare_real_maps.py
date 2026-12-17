"""EasyNav maps for the online runs on the real URJC sequences (run_real.sh), in the corrected map frame:

    python prepare_real_maps.py <out dir>

Per sequence r, from the OTHER sequences' scans at their ground truth (inout_sim/config/urjc_<r>_trajectory.txt,
old map frame -> old2new): real_<r>_full_bonxai.pcd, real_<r>_indoor_bonxai.pcd (scans taken under a roof). The
NavMap (real.navmap: the ground around the routes) comes from the four sequences: it only gives the height.
Also <out>/real_<r>_gt.tum (new frame) and the initial poses (printed as yaml into <out>/real_<r>.params.yaml).
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchlib import DATA  # noqa: E402
from extract import FRAMES, quat_R, yaw_of  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
ROUTES = ('gi1', 'gi2', 'gb1', 'gc1')
CXY, CZ = np.array(FRAMES['old2new_cxy']), np.array(FRAMES['old2new_cz'])
TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'i2nav_tools')
HDR = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
       'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
       'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n')


def old2new(P):
    A = np.c_[P[:, :2], np.ones(len(P))]
    return np.c_[P[:, :2] + A @ CXY, P[:, 2] + A @ CZ]


def write(fn, data):
    with open(fn, 'wb') as f:
        f.write((HDR % (len(data), len(data))).encode())
        f.write(data.astype(np.float32).tobytes())


def dedup(a, size=0.1):
    k = np.floor(a[:, :3] / size).astype(np.int64)
    _, i = np.unique(k[:, 0] * 1000003 + k[:, 1] * 1009 + k[:, 2], return_index=True)
    return a[i]


clouds, gts = {}, []
for r in ROUTES:
    d = np.load(os.path.join(DATA, f'real_{r}.npz'))
    lab = np.load(os.path.join(DATA, f'realseq_{r}.npz'))
    g = np.loadtxt(os.path.expanduser(f'~/inout_ws/src/inout_sim/config/urjc_{r}_trajectory.txt'))
    all_t = d['all_scan_t'][:len(g)]
    off, pts = d['scan_off'], d['scan_pts']
    full, indoor, last = [], [], None
    for i, t in enumerate(d['scan_t']):
        k = min(np.searchsorted(all_t, t), len(g) - 1)
        if last is not None and np.linalg.norm(g[k, 1:3] - last[1:3]) < 0.5 and abs(yaw_of(g[k, 4:8]) - yaw_of(last[4:8])) < 0.2:
            continue
        last = g[k]
        R = quat_R(g[k, 4:8])
        p = pts[off[i]:off[i + 1]].astype(np.float32) * 0.01
        w = old2new(p @ R.T + g[k, 1:4])
        vp = old2new((R @ np.array([0.0, 0.0, 0.8]) + g[k, 1:4])[None])
        c = np.column_stack([w, np.tile(vp, (len(w), 1))])
        full.append(c)
        if lab['label'][min(k, len(lab['label']) - 1)] == 0:
            indoor.append(c)
    clouds[r] = (dedup(np.concatenate(full)), dedup(np.concatenate(indoor)) if indoor else np.zeros((0, 6)))
    # ground truth in the new frame (the yaw turned as the frame is)
    xyz = old2new(g[:, 1:4])
    ahead = old2new(g[:, 1:4] + np.c_[np.cos([yaw_of(q) for q in g[:, 4:8]]), np.sin([yaw_of(q) for q in g[:, 4:8]]),
                                      np.zeros(len(g))])
    yaw = np.arctan2(ahead[:, 1] - xyz[:, 1], ahead[:, 0] - xyz[:, 0])
    tum = np.column_stack([all_t, xyz, g[:, 4:8]])
    np.savetxt(os.path.join(out, f'real_{r}_gt.tum'), tum, fmt='%.6f',
               header='t x y z qx qy qz qw: base_footprint in the corrected map frame (old GT + old2new)')
    gts.append(tum)
    with open(os.path.join(out, f'real_{r}.params.yaml'), 'w') as f:
        f.write(f'# URJC {r} (2026-11-13): initial pose (the ground truth\'s first pose, corrected map frame)\n'
                'localizer_node:\n  ros__parameters:\n    amcl:\n      initial_pose: {x: %.3f, y: %.3f, z: %.2f, yaw: %.4f}\n'
                % (xyz[0, 0], xyz[0, 1], xyz[0, 2], yaw[0]))
    print(r, len(clouds[r][0]), len(clouds[r][1]), flush=True)

sh = 'set +u; source /opt/ros/rolling/setup.bash; source ~/inout_ws/install/setup.bash; '
tool = 'ros2 run easynav_hybrid_localizer navmap_from_viewpoints '
# NavMap: the ground around every route
write(os.path.join(out, 'all_vp.pcd'), dedup(np.concatenate([clouds[r][0] for r in ROUTES])))
np.savetxt(os.path.join(out, 'all_gt.tum'), np.concatenate(gts), fmt='%.6f')
subprocess.run(['python3', '-P', os.path.join(TOOLS, 'make_ground_cloud.py'), '--cloud', f'{out}/all_vp.pcd',
                '--gt', f'{out}/all_gt.tum', '--out', f'{out}/ground_vp.pcd'], check=True,
               env=dict(os.environ, PYTHONPATH=TOOLS))
subprocess.run(['bash', '-c', sh + tool + f'--input {out}/ground_vp.pcd --navmap {out}/real.navmap'], check=True)
for r in ROUTES:
    others = [o for o in ROUTES if o != r]
    for kind, j in (('full', 0), ('indoor', 1)):
        vp = os.path.join(out, f'{r}_{kind}_vp.pcd')
        write(vp, dedup(np.concatenate([clouds[o][j] for o in others])))
        subprocess.run(['bash', '-c', sh + tool + f'--input {vp} --bonxai {out}/real_{r}_{kind}_bonxai.pcd'], check=True)
        os.remove(vp)
os.remove(os.path.join(out, 'all_vp.pcd'))
