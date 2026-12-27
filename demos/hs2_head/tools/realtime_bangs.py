"""Bake the HS2 fringe and face-framing locks from the existing strand groom."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _unit(a):
    return a / np.maximum(1e-10, np.linalg.norm(a, axis=-1, keepdims=True))


def _ramp(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3 - 2 * x)


def _paint(width, rng, long):
    """Pack variation, transverse slope, optical thickness and tip coverage."""
    u, t = np.meshgrid(np.arange(width), np.linspace(0, 1, 512))
    x = np.arange(width)

    def noise(sigma):
        n = gaussian_filter1d(rng.normal(size=width), sigma, mode="reflect")
        return (n - n.mean()) / n.std()

    # Drift the highlights along the fibers, without displacing the silhouette.
    bend = np.interp(u, x, noise(6)) * 1.4
    s = u + np.sin(t * 5.2) * bend + .5 * np.sin(t * 9 + u * .15)
    wide = np.interp(s, x, noise(4))
    small = np.interp(s, x, noise(1.1))
    fine = np.interp(s, x, noise(.32))
    height = wide * .65 + small * .4 + fine * .13
    shade = 128 + 19 * height + 19 * fine
    slope = 128 - 97 * np.gradient(height, axis=1)
    jagged = .46 * noise(3) + .36 * noise(.9) + .28 * noise(.3)
    tip = (.936 if long else .950) + np.clip(jagged, -2, 1.35) * (.021 if long else .009)
    fade = _ramp((tip - t) / (.137 if long else .070) + .5)
    edge = np.minimum(u, width - 1 - u)
    coverage = fade * _ramp((edge - 1 + .6 * fine) / (5 if long else 3) + 1 - _ramp((t - .35) * 4))
    coverage *= .32 + .68 * _ramp((t + .014 * fine) / .16)
    thickness = (190 + 23 * height + 42 * (1 - t)) * (.26 + .74 * coverage)
    rgba = np.stack((shade, slope, thickness, 255 * coverage), axis=-1)
    return np.clip(np.rint(rgba), 0, 255).astype(np.uint8)


def _fringe(lines):
    """Fit neighboring guide bundles to one continuous, seam-free surface."""
    azimuth = np.arctan2(lines[:, 15, 0], lines[:, 15, 2] - .2)
    samples = np.linspace(azimuth.min(), azimuth.max(), 73)
    weights = np.exp(-.5 * ((samples[:, None] - azimuth) / .044) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    points = (weights @ lines.reshape(len(lines), -1)).reshape(len(samples), -1, 3)
    points = gaussian_filter1d(points, .78, axis=0, mode="nearest").swapaxes(0, 1)
    t = np.linspace(0, 1, len(points))[:, None, None]
    u = np.linspace(0, 1, len(samples))[None, :, None]
    # Strands cross at the part. Preserve the crown height, but monotonically
    # distribute the roots to prevent a folded fan of reversed triangles.
    fan = gaussian_filter1d(points, 2.5, axis=1)
    fan[..., 0:1] = points[:, :1, :1] * (1 - u) + points[:, -1:, :1] * u
    fan[0, :, 0] = .07 * (u[0, :, 0] - .5)
    points = fan + _ramp((t - .16) / .27) * (points - fan)
    radial = _unit(points - [0, 19.24, 0])
    wave = np.sin(83 * u + 3 * t) + .54 * np.sin(119 * u - t * 5)
    points += radial * _ramp(t * 6) * (.013 + .003 * wave)
    # Extend the final rows to leave space for alpha-tapered strand ends.
    points += _unit(np.gradient(points, axis=0)) * _ramp((t - .73) / .27) * (.044 + .009 * wave)
    return points


def _lock(lines):
    """A rounded cross-section keeps the framing lock visible in side views."""
    center = lines.mean(axis=0)[:, None]
    t = np.linspace(0, 1, len(center))[:, None, None]
    u = np.linspace(-1, 1, 14)[None, :, None]
    direction = _unit(np.gradient(center, axis=0))
    side = _unit(np.cross(center - [0, 19.24, 0], direction))
    outward = np.cross(direction, side)
    size = .05 + .95 * _ramp(t * 3.3)
    width = size * (.123 - .060 * _ramp((t - .73) / .27))
    bulge = size * (.049 - .022 * _ramp((t - .81) / .19))
    return (center + width * side * u + bulge * outward * (1 - 1.55 * u**2)
            + direction * _ramp((t - .78) / .22) * (.115 - .081 * u**2))


def _wisps(lines, surface, long):
    """Retain eight exposed, tapered strand ends from each source group."""
    if long:
        # Pick the outside of the bundle in both profile and portrait views.
        scores = lines[:, -5:, ::2].mean(axis=1)
        scores = (scores - scores.mean(axis=0)) / scores.std(axis=0)
        angles = np.arange(8) * np.pi / 4
        order = np.argsort(scores @ np.array([np.cos(angles), np.sin(angles)]), axis=0)
        picks = []
        for i, column in enumerate(order.T):
            picks.append(next(j for j in column[-2 - i::-1] if j not in picks))
    else:
        groups = np.array_split(np.argsort(lines[:, -1, 0]), 8)
        picks = [g[np.argsort(lines[g, -1, 1])[len(g) // 32]] for g in groups]
    points = lines[picks, -9:].copy()
    # Start each wisp on the fitted surface so the free end cannot float.
    dist = points[:, :1] - surface[-9, 2:-2]
    anchor = np.linalg.norm(dist, axis=-1).argmin(axis=1) + 2
    t = np.linspace(0, 1, 9)[None, :, None]
    base = surface[-9:, anchor].swapaxes(0, 1)
    points = base + (points - base) * _ramp(t * 2.7)
    tangent = _unit(np.gradient(points, axis=1))
    across = _unit(np.cross(points - [0, 19.24, 0], tangent))
    normal = np.cross(tangent, across)
    tilt = np.where(np.arange(8) % 2, 1, -1)[:, None, None]
    delta = .00127 * (1 - .85 * t**3) * _unit(across + tilt * normal)
    points[:, 0] -= normal[:, 0] * .004
    attrs = np.broadcast_to([2/512, 2/512, 0., 0., 2.91], (*points.shape[:2], 5)).copy()
    attrs[..., 2] = np.arange(8)[:, None] / 8
    attrs[..., 3] = t[..., 0] * (.56 if long else .4)
    frame = np.concatenate([points, normal, tangent, attrs], axis=-1)
    verts = np.repeat(frame[:, :, None], 2, axis=2)
    verts[:, :, 0, :3] -= delta
    verts[:, :, 1, :3] += delta
    start = np.arange(8)[:, None] * 18 + 2 * np.arange(8)
    quads = start[..., None] + [0, 2, 1, 1, 2, 3]
    return verts.reshape(-1, 14), quads.reshape(-1, 3)


def build(lines):
    """Return indexed geometry and a local 512 px atlas for the hair baker."""
    lines = np.asarray(lines, dtype=np.float64)
    rng = np.random.default_rng(3841)
    vertices, faces, tiles = [], [], []

    def add_surface(group, offset, width, inset_rows):
        long = offset != 0
        points = _lock(group) if long else _fringe(group)
        rows, cols = points.shape[:2]
        tiles.append(_paint(width, rng, long))
        u, t = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
        tangent = _unit(np.gradient(points, axis=0))
        normal = _unit(np.cross(tangent, np.gradient(points, axis=1)))
        normal = _unit(gaussian_filter1d(normal, 1., axis=1))
        tangent = _unit(tangent - normal * np.sum(normal * tangent, axis=-1, keepdims=True))
        tex_u = (offset + .5 + (width - 1) * u) / 512
        tex_v = (.5 + 511 * t) / 512
        detail_u = u * (.18 if long else 1.72)
        detail_v = t * (1.57 if long else 1.06)
        gain = .68 + .32 * _ramp(t * 3.2)
        grid = np.dstack((points, normal, tangent, tex_u, tex_v, detail_u, detail_v, gain))

        def append_grid(g):
            first = sum(len(v) for v in vertices)
            idx = np.arange(g.shape[0] * cols).reshape(-1, cols)[:-1, :-1].ravel() + first
            faces.append(idx[:, None] + [0, cols, 1])
            faces.append(idx[:, None] + [1, cols, cols + 1])
            vertices.append(g.reshape(-1, 14))

        append_grid(grid)
        # Only the ends need a second depth layer. Its leading edge is buried.
        inner = grid[-inset_rows:].copy()
        inner[..., :3] -= inner[..., 3:6] * (.034 if long else .025)
        inner[..., :3] -= inner[..., 6:9] * .012
        inner[..., 9] = (2 * offset + width) / 512 - inner[..., 9]
        inner[..., 11] += .23
        inner[..., 13] *= .71
        append_grid(inner)
        tips, indices = _wisps(group, points, long)
        faces.append(indices + sum(len(v) for v in vertices))
        vertices.append(tips)

    short = lines[:, -1, 1] > 18.65
    add_surface(lines[short], 0, 384, 6)
    for i, side in enumerate((-1, 1)):
        group = lines[~short & (side * lines[:, -1, 0] > 0)]
        add_surface(group, 384 + 64 * i, 64, 12)
    # A constant thin-fiber sample in the buried root margin serves all tips.
    tiles[0][:4, :4] = [133, 128, 62, 0]
    return (np.concatenate(vertices).astype(np.float32),
            np.concatenate(faces).astype(np.uint32), np.concatenate(tiles, axis=1))
