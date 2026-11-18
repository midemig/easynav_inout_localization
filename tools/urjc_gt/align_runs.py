import sys, time
import numpy as np
import small_gicp
from build_cloud import accumulate
from scans_io import load_scans
tic = time.time()
s03 = load_scans('p03'); g03 = np.load('p03_geo.npz')
s00 = load_scans('p00'); g00 = np.load('p00_geo.npz')
M03 = accumulate(s03, g03['poses'], g03['stamps'], voxel=0.1)
print('M03', M03.shape, time.time() - tic, flush=True)
M00 = accumulate(s00, g00['poses'], g00['stamps'], voxel=0.1)
print('M00', M00.shape, time.time() - tic, flush=True)
np.save('M03_geo.npy', M03.astype(np.float32)); np.save('M00_geo.npy', M00.astype(np.float32))
T = np.eye(4)
for dist, ds in [(6.0, 0.5), (3.0, 0.4), (1.5, 0.3), (0.7, 0.2), (0.4, 0.2)]:
    tgt, ttree = small_gicp.preprocess_points(M03, downsampling_resolution=ds, num_threads=12)
    src, _ = small_gicp.preprocess_points(M00, downsampling_resolution=ds, num_threads=12)
    res = small_gicp.align(tgt, src, ttree, T, registration_type='GICP', max_correspondence_distance=dist, num_threads=12, max_iterations=50)
    T = res.T_target_source
    print('dist %.1f inliers %d/%d err %.1f  t=%s yaw=%.2f deg' % (dist, res.num_inliers, src.size(), res.error, np.round(T[:3, 3], 3), np.degrees(np.arctan2(T[1, 0], T[0, 0]))), flush=True)
np.save('T_00_to_03.npy', T)
print('total', time.time() - tic)
