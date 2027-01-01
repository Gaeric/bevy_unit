"""C2b: discrete surface intersections and local shape diagnostics (float64 metres)."""

import numpy as np

from physics_assets import require


CELL_M = .025
EPS_M = 1e-9


def rotation(yaw):
    """Local to world, row vectors."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def norm(x):
    return np.linalg.norm(x, axis=-1)


def grid(lo, hi):
    """Emit every cell spanned by each AABB. Coordinates fit in signed 16 bits."""
    start = np.floor(lo / CELL_M).astype(int)
    end = np.floor(hi / CELL_M).astype(int)
    require(start.min() >= -32768 and end.max() <= 32767, 'grid overflow')
    sizes = end - start + 1
    counts = sizes.prod(axis=1)
    ids = np.repeat(np.arange(len(start)), counts)
    k = np.arange(len(ids)) - (counts.cumsum() - counts)[ids]
    nx, ny, _ = sizes[ids].T
    x, y, z = start[ids].T
    return (x + k % nx) + ((y + k // nx % ny) << 16) + ((z + k // (nx*ny)) << 32), ids


class Surface:
    def __init__(self, triangles):
        self.triangles = triangles
        self.lo = triangles.min(axis=1) - EPS_M
        self.hi = triangles.max(axis=1) + EPS_M
        keys, ids = grid(self.lo, self.hi)
        order = keys.argsort()
        self.keys, self.ids = keys[order], ids[order]

    def self_hits(self, faces):
        """Unordered pairs without shared particles; adjacent foldovers are not tested."""
        return self.hits(self.triangles, self_faces=faces)

    def hits(self, skirt, *, self_faces=None):
        lo, hi = skirt.min(axis=1), skirt.max(axis=1)
        keys, ids = grid(lo, hi)
        first = self.keys.searchsorted(keys)
        counts = self.keys.searchsorted(keys, side='right') - first
        i = np.repeat(ids, counts)
        j = self.ids[np.arange(len(i)) + np.repeat(first + counts - counts.cumsum(), counts)]
        keep = ((hi[i] >= self.lo[j]) & (lo[i] <= self.hi[j])).all(axis=1)
        n = len(self.triangles)
        i, j = np.divmod(np.unique(i[keep]*n + j[keep]), n)
        if self_faces is not None:
            shared = (self_faces[i, :, None] == self_faces[j, None, :]).any((1, 2))
            keep = (i < j) & ~shared
            i, j = i[keep], j[keep]
        hit, crossing = intersect(skirt[i], self.triangles[j])
        return np.column_stack([i[hit], j[hit], crossing[hit]])


def intersect(a, b):
    """Paired triangle SAT, including in-plane axes. Distinguish transverse cuts from touches."""
    ea, eb = (np.roll(t, -1, axis=1) - t for t in (a, b))
    na, nb = (np.cross(e[:, 0], e[:, 1]) for e in (ea, eb))
    require(np.all(norm(na) > 0) and np.all(norm(nb) > 0), 'degenerate candidate triangle')
    axes = np.concatenate([na[:, None], nb[:, None],
                           np.cross(ea[:, :, None], eb[:, None]).reshape(len(a), 9, 3),
                           np.cross(na[:, None], ea), np.cross(nb[:, None], eb)], axis=1)
    length = norm(axes)
    pa, pb = (np.einsum('nki,nji->nkj', axes, t-a[:, :1]) for t in (a, b))
    # Overlap on every nonzero axis. For a strict cut both directions must
    # overlap by > epsilon, including on the two triangle normals.
    depth = np.minimum(pa.max(2)-pb.min(2), pb.max(2)-pa.min(2))
    hit = (depth >= -EPS_M*length).all(1)
    crossing = ((length == 0) | (depth > EPS_M*length)).all(1)
    return hit, crossing


def area(tri):
    return norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])) / 2


def lengths(points, edges):
    return norm(points[edges[:, 1]] - points[edges[:, 0]])


def shape(points, rest, faces, edges):
    """Signed strain on the worst absolute edge; minimum area independent of expansion."""
    l0, l = lengths(rest, edges), lengths(points, edges)
    a0, a = area(rest[faces]), area(points[faces])
    require(np.all(np.isfinite(points)) and min(l0.min(), l.min(), a0.min(), a.min()) > 0,
            'nonfinite or degenerate skirt')
    strain, ratio = l/l0 - 1, a/a0
    e, f = abs(strain).argmax(), ratio.argmin()
    return dict(edge=edges[e].tolist(), strain=float(strain[e]), rest_mm=float(l0[e]*1000),
                length_mm=float(l[e]*1000), face=int(f), area_ratio=float(ratio[f]),
                rest_mm2=float(a0[f]*1e6), area_mm2=float(a[f]*1e6))


def detail(points, face):
    tri = points[face]
    lengths_mm = norm(np.roll(tri, -1, axis=0) - tri) * 1000
    area_mm2 = float(area(tri[None])[0]*1e6)
    return dict(edges_mm=lengths_mm.tolist(), area_mm2=area_mm2,
                altitude_mm=float(2*area_mm2/lengths_mm.max()))
