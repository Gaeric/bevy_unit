"""Bake compact curved locks from the render groom. All distances are world units."""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _ramp(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def _atlas(height):
    """Periodic ridges in the direction of growth, with staggered ends."""
    rng = np.random.default_rng(height)
    v, u = np.mgrid[0:1:complex(height), 0:1:256j]
    x = u + .014*np.sin(2*np.pi*(2*u+1.4*v)) + .009*np.sin(2*np.pi*(3*u-v))
    ridge = np.zeros_like(x)
    slope = np.zeros_like(x)
    for n, amp in [(5, .6), (9, .48), (13, .38), (19, .28), (31, .24), (49, .14)]:
        p = 2*np.pi*(n*x + rng.random() + .11*np.sin(9*v + rng.random()*6))
        ridge += amp*np.cos(p)
        slope += amp*(n/12)**.55*np.sin(p)
    split = .95 + .032*np.sin(2*np.pi*7*x + .4*ridge) + .016*np.sin(2*np.pi*21*x)
    alpha = 1-_ramp(split-.045, split, v)
    density = .3 + .7*(1-_ramp(.70, .98, v))
    packed = np.stack([128+32*ridge, 128+55*slope, (186+22*ridge)*density, 255*alpha], -1)
    return np.clip(np.rint(packed), 0, 255).astype(np.uint8)


def _grid(parts, p, n, u, v, width, gain):
    """Emit connected strips. A duplicated seam keeps filtering local."""
    h, w, _ = p.shape
    t = _unit(np.gradient(p, axis=0))
    n = _unit(n - t*(t*n).sum(-1, keepdims=True))
    length = np.linalg.norm(np.diff(p.mean(1), axis=0), axis=-1)
    arc = np.r_[0, np.cumsum(length)][:, None]
    attrs = np.stack(np.broadcast_arrays(u, v, u*width/.7, arc/1.5, gain), -1)
    verts = np.concatenate((p, n, t, attrs), axis=-1).reshape(-1, 14)
    base = sum(len(vert) for vert, _ in parts)
    idx = base + np.arange(h*w).reshape(h, w)[:-1, :-1].ravel()
    faces = idx[:, None] + np.array([0, 1, w, w, 1, w+1])
    parts.append((verts, faces.reshape(-1, 3)))


def _tube(parts, lines, sides, steps, gain, phase, tie_axis=None):
    # Fit each section on the normal plane. Longitudinal spread near the
    # ends of the groom should not inflate the diameter of the lock.
    curl = tie_axis is None
    lines = lines.astype(np.float64)
    t = np.linspace(0, 1, steps+1)
    if not curl:
        # Concentrate rings on the tight bend above the tie. The lower
        # lengths are nearly straight and need fewer samples.
        t = .48*t + .52*t*t
    sample = np.linspace(0, 1, lines.shape[1])

    def resample(a, sigma):
        return CubicSpline(sample, gaussian_filter1d(a, sigma, axis=0, mode='nearest'))(t)

    center = resample(np.median(lines, axis=0), .48)
    center[0] = lines[:, 0].mean(axis=0)
    direction = _unit(np.gradient(center, axis=0))
    if curl:
        # The groom is ordered across the width of each temple strand.
        across = resample(lines[-90:].mean(0)-lines[:90].mean(0), .95)
    else:
        direction[0] = tie_axis
        # Parallel transport the frame from the tie to the ends.
        across = np.empty_like(direction)
        last = np.array([1., 0., 0.])
        for i, d in enumerate(direction):
            last = _unit(last-d*np.dot(last, d))
            across[i] = last
    b = _unit(np.cross(direction, across))
    a = np.cross(b, direction)
    delta = lines-CubicSpline(t, center)(sample)

    def radius(axis):
        dist = np.einsum('ijk,jk->ij', delta, CubicSpline(t, axis)(sample))
        r = resample(np.percentile(abs(dist), 95, axis=0), 1.1)
        if curl:
            return np.clip(1.055*r, .008, .071-.042*_ramp(.24, .44, t))
        return np.clip((.72+.40*_ramp(0, .32, t))*r, .013, .25)

    ra, rb = radius(a), radius(b)
    taper = 1-.91*_ramp(.81 if curl else .7, 1, t)
    u = np.linspace(0, 1, sides+1)[None, :]
    angle = (2*np.pi*u + phase)[..., None]
    ca = np.cos(angle)*a[:, None]
    sb = np.sin(angle)*b[:, None]
    radial = ra[:, None, None]*ca + rb[:, None, None]*sb
    p = center[:, None]+taper[:, None, None]*radial
    n = _unit(rb[:, None, None]*ca + ra[:, None, None]*sb)
    perimeter = np.pi*np.median(ra+rb)
    brightness = .65+(gain-.65)*_ramp(0, .2, t)
    _grid(parts, p, n, u, t[:, None], perimeter, brightness[:, None])


def _wisp(parts, points, radius, seed):
    # A narrow, tapered ribbon on an actual groom path.
    tangent = _unit(np.gradient(points, axis=0))
    side = np.empty_like(tangent)
    last = np.array([np.cos(seed), 0., np.sin(seed)])
    for i, d in enumerate(tangent):
        last = _unit(last-d*np.dot(last, d))
        side[i] = last
    v = np.linspace(0, 1, len(points))
    width = radius*(.09+.91*_ramp(0, .15, v))*(1-.96*_ramp(.61, 1, v))
    p = points[:, None] + np.array([-1, 1])[None, :, None]*(width[:, None]*side)[:, None]
    normal = np.cross(side, tangent)[:, None]
    u = (seed % .88) + np.array([0., .004])[None, :]
    _grid(parts, p, normal, u, .8*v[:, None], .5, 1.08)


def _pack(parts, height):
    vertices, triangles = zip(*parts)
    return (np.concatenate(vertices).astype(np.float32),
            np.concatenate(triangles).astype(np.uint32), _atlas(height))


def curls(lines):
    parts = []
    for i, lock in enumerate(np.split(lines, 2)):
        _tube(parts, lock, 8, 90, 1., i*np.pi)
        # Follow the outermost guides, including several different lengths
        # around the last turn. Keep the inner silhouette clean.
        for j, (index, start) in enumerate([(1, 0), (-3, 0), (22, 16), (-25, 16),
                                            (3, 50), (-13, 50), (68, 50), (-75, 50)]):
            _wisp(parts, lock[index, start:], .00165, .5+1.37*j+i)
    return _pack(parts, 384)


def tail(lines):
    parts = []
    # Cluster complete trajectories so that adjacent locks can separate and
    # cross without a change in membership between consecutive rings.
    features = lines[:, [6, 13, 20, 27]].reshape(len(lines), -1)
    _, labels = kmeans2(features, 13, iter=32, minit='++', seed=871)
    # All roots lie on a common plane within the narrow accessory. Match
    # that plane before the locks start to fan out in different directions.
    axis = np.linalg.eigh(np.cov(lines[:, 0].T))[1][:, 0]
    if axis @ (lines[:, 1]-lines[:, 0]).mean(axis=0) < 0:
        axis *= -1
    for i in range(13):
        lock = lines[labels == i]
        _tube(parts, lock, 6, 28, .94+.08*np.sin(4*i), i*.85, axis)
        if i % 2:
            outer = lock[:, 4:10, 1].mean(axis=1).argmax()
            _wisp(parts, lock[outer, :17], .00171, 1.39*i)
        else:
            end = np.linalg.norm(lock[:, -1]-lock[:, -1].mean(0), axis=1)
            _wisp(parts, lock[np.argmax(end), 12:], .0021, 1.39*i)
    return _pack(parts, 512)
