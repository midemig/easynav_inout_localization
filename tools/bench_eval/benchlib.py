"""Shared helpers of the offline evaluation: sequences, 2D scans, grid maps."""
import glob
import os

import numpy as np

DATA = os.environ.get('INOUT_EVAL', os.path.expanduser('~/inout_data/eval'))
LEVER = np.array([-0.24, 0.095])          # base_footprint -> GNSS antenna
BAND = (0.4, 2.2)                          # m over base_footprint (gravity aligned)
RES = 0.1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class Seq:
    def __init__(self, name):
        self.name = name
        d = np.load(os.path.join(DATA, name + '.npz'))
        self.odom, self.imu = d['odom'], d['imu']
        self.gps = d['gps'] if 'gps' in d else np.zeros((0, 7))
        self.gt = d['gt'] if 'gt' in d else None
        self.label_t = d['label_t'] if 'label_t' in d else None
        self.label = d['label'] if 'label' in d else None
        self.scan_t, self.off, self.pts = d['scan_t'], d['scan_off'], d['scan_pts']

    def scan2d(self, i, cell=0.2, max_range=30.0):
        """scan i as 2D points (base frame): the height band, one point per cell."""
        p = self.pts[self.off[i]:self.off[i + 1]].astype(np.float32) * 0.01
        p = p[(p[:, 2] > BAND[0]) & (p[:, 2] < BAND[1])][:, :2]
        p = p[np.einsum('ij,ij->i', p, p) < max_range ** 2]
        k = np.floor(p / cell).astype(np.int64)
        _, j = np.unique(k[:, 0] * 100003 + k[:, 1], return_index=True)
        return p[j]

    def gt_at(self, t):
        g = self.gt
        return np.column_stack([np.interp(t, g[:, 0], g[:, 1]), np.interp(t, g[:, 0], g[:, 2]),
                                np.interp(t, g[:, 0], np.unwrap(g[:, 3]))])

    def label_at(self, t):
        return self.label[np.clip(np.searchsorted(self.label_t, t), 0, len(self.label) - 1)]


def sequences():
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(DATA, 'seq_*.npz')))


class GridMap:
    """2D occupancy (hit counts) and its distance field."""

    def __init__(self, origin, shape, res=RES):
        self.origin, self.res = np.asarray(origin, float), res
        self.hits = np.zeros(shape, np.uint16)
        self.dist = None

    def add(self, xy):
        ij = np.floor((xy - self.origin) / self.res).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.hits.shape[0]) & (ij[:, 1] < self.hits.shape[1])
        np.add.at(self.hits, (ij[ok, 0], ij[ok, 1]), 1)

    def finish(self, min_hits=3, max_dist=2.0):
        from scipy.ndimage import distance_transform_edt
        occ = self.hits >= min_hits
        self.dist = np.minimum(distance_transform_edt(~occ) * self.res, max_dist).astype(np.float32)
        self.gx, self.gy = np.gradient(self.dist, self.res)
        return self

    def save(self, fn):
        np.savez_compressed(fn, origin=self.origin, res=self.res, hits=self.hits)

    @staticmethod
    def load(fn, **kw):
        d = np.load(fn)
        m = GridMap(d['origin'], d['hits'].shape, float(d['res']))
        m.hits = d['hits']
        return m.finish(**kw)

    def lookup(self, xy):
        """distance and its gradient at xy (bilinear), max distance outside."""
        u = (xy - self.origin) / self.res - 0.5
        i0 = np.floor(u).astype(int)
        f = u - i0
        n0, n1 = self.dist.shape
        ok = (i0[:, 0] >= 0) & (i0[:, 1] >= 0) & (i0[:, 0] < n0 - 1) & (i0[:, 1] < n1 - 1)
        i, j = np.where(ok, i0[:, 0], 0), np.where(ok, i0[:, 1], 0)
        fx, fy = f[:, 0], f[:, 1]

        def bil(a):
            return (a[i, j] * (1 - fx) * (1 - fy) + a[i + 1, j] * fx * (1 - fy)
                    + a[i, j + 1] * (1 - fx) * fy + a[i + 1, j + 1] * fx * fy)
        big = float(self.dist.max())
        d = np.where(ok, bil(self.dist), big)
        g = np.stack([np.where(ok, bil(self.gx), 0.0), np.where(ok, bil(self.gy), 0.0)], 1)
        return d, g
