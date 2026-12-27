"""Bake the ordered HS2 scalp groom into one shell and sparse contour fibers."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from cap_guides import CENTER, SCALE


COLUMNS = 128
STEPS = 24
WISPS = 48


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _smooth(v):
    t = np.clip(v, 0, 1)
    return t * t * (3 - 2 * t)


def _wrap(v, sigma):
    return gaussian_filter1d(v, sigma, axis=0, mode="wrap")


def _bake():
    rng = np.random.default_rng(9137)
    x = np.arange(1024)
    v = np.linspace(0, 1, 512)[:, None]

    def band(sigma):
        data = _wrap(rng.normal(size=len(x)), sigma)
        return data / data.std()

    # Vary the phase of neighboring locks independently as they sweep back.
    # The shell has a UV split down the nape, so all filtering is circular.
    wind = np.sin(np.pi * v) * (1.9 * band(18) + np.sin(8 * v + band(28)))
    u = x + wind
    large = np.interp(u, x, band(10), period=len(x))
    small = np.interp(u, x, band(2.4), period=len(x))
    fibers = np.interp(u + .6 * np.sin(14 * v + band(6)), x, band(.47), period=len(x))
    ridge = large * .72 + small * .42
    slope = np.roll(ridge, -1, axis=1) - np.roll(ridge, 1, axis=1)
    # Individually stagger the exposed follicles at the temple. Fade the
    # buried part of each root, retaining full coverage under the body.
    edge = .008 + .005 * band(7) + .007 * band(.35)
    coverage = _smooth((v - np.clip(edge, -.007, .03)) / .068)
    root = 1 - _smooth((v - .075) / .16)
    brightness = 128 + 18 * ridge + 28 * fibers
    thickness = 176 + 45 * root + 34 * _smooth((v - .78) / .22) - 14 * ridge
    rgba = np.stack((brightness, 128 + 81 * slope + 10 * fibers,
                     thickness, 255 * coverage), axis=-1)
    # Constant UV for the thin ribbons. The patch lies inside the tie.
    # Subpixel hairs should not block whole texels in the shadow map.
    rgba[-6:, :6] = [134, 128, 67, 0]
    return np.rint(np.clip(rgba, 0, 255)).astype(np.uint8)


def _sample(lines):
    # cap_guides stores fibers in order of their follicles around the scalp.
    # Fit the early-emerging hairs, excluding short unbound flyaways. Take
    # the radius separately so that averaging directions never flattens
    # the crown. The upper quantile leaves a little room for loose hairs.
    tie = np.median(lines[:, -1], axis=0)
    pole = tie - CENTER
    pole[0] = 0
    pole = _unit(pole / SCALE)
    batch = len(lines) // COLUMNS
    groups = np.roll(lines, batch // 2, axis=0).reshape(COLUMNS, batch, -1, 3)
    full = np.linalg.norm(groups[:, :, -1] - tie, axis=-1) < .15
    alignment = _unit((groups[:, :, 0] - CENTER) / SCALE) @ pole
    indices = np.argsort(np.where(full, alignment, 2))[:, :batch // 3]
    outer = groups[np.arange(COLUMNS)[:, None], indices]
    rays = (outer - CENTER) / SCALE
    radii = np.linalg.norm(rays, axis=-1)
    radius = np.quantile(radii, .89, axis=1)
    direction = _unit(_wrap(_unit(rays).mean(axis=1), .7))
    shell = CENTER + SCALE * _wrap(radius, 1.1)[..., None] * direction
    # Select the most exposed strands per sector, so the few strongly
    # raised temple hairs do not consume the entire silhouette budget.
    mid = slice(8, 21)
    excess = np.linalg.norm((groups[:, :, mid] - CENTER) / SCALE, axis=-1)
    score = (excess - radius[:, None, mid]).mean(axis=-1)
    score = np.where(full, score, -np.inf).ravel()
    picks = [block[np.argmax(score[block])] for block in np.array_split(np.arange(len(lines)), WISPS)]
    wisps = groups.reshape(lines.shape)[picks]
    controls = np.r_[shell, wisps]
    samples = CubicSpline(np.linspace(0, 1, controls.shape[1]), controls, axis=1)
    points = samples(np.linspace(0, 1, STEPS + 1))
    return points[:COLUMNS], points[COLUMNS:]


def _shell(points):
    along = np.gradient(points, axis=1)
    tangent = _unit(along)
    across = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    radial = (points - CENTER) / SCALE**2
    # Above the ears the comb folds back over itself. Blend the frame
    # with the head normal to keep shading continuous across that fold.
    normal = _unit(np.cross(across, along))
    normal *= np.where((normal * radial).sum(axis=-1, keepdims=True) < 0, -1, 1)
    normal = _wrap(normal, .9) + .5 * _unit(radial)
    normal = _unit(normal - tangent * (normal * tangent).sum(axis=-1, keepdims=True))
    frame = np.concatenate((points, normal, tangent), axis=-1)
    frame = np.r_[frame, frame[:1]]
    u, v = np.meshgrid(np.linspace(0, 1, COLUMNS + 1), np.linspace(0, 1, STEPS + 1), indexing="ij")
    gain = .85 + .15 * _smooth((v - .055) / .18) - .22 * _smooth((v - .8) / .2)
    attrs = np.stack((u, v, 4 * u, 1.24 * v, gain), axis=-1)
    return np.concatenate((frame, attrs), axis=-1).reshape(-1, 14)


def _ribbons(points):
    tangent = _unit(np.gradient(points, axis=1))
    across = _unit(np.cross(tangent, points - CENTER))
    normal = np.cross(across, tangent)
    # Cant each ribbon towards the radial direction so it remains visible
    # edge-on at the silhouette, without camera-dependent vertex expansion.
    rng = np.random.default_rng(137)
    width = rng.uniform(.0014, .0021, (WISPS, 1))
    tilt = rng.choice([-1, 1], (WISPS, 1, 1))
    offset = width[..., None] * _unit(across + 1.3 * tilt * normal)
    v = np.broadcast_to(np.linspace(0, 1, STEPS + 1), (WISPS, STEPS + 1))
    gain = 2 + .77 + .28 * np.sin(np.pi * v)
    attrs = np.stack((np.full_like(v, 3 / 1024), np.full_like(v, 509 / 512),
                      np.broadcast_to(rng.random((WISPS, 1)), v.shape), v, gain), axis=-1)
    verts = np.concatenate((points, normal, tangent, attrs), axis=-1)
    strips = np.repeat(verts[:, None], 2, axis=1)
    strips[:, :, :, :3] += np.array([-.5, .5])[None, :, None, None] * offset[:, None]
    return strips.reshape(-1, 14)


def build(lines):
    """Return position, normal, tangent, atlas UV, detail UV and gain per vertex."""
    shell, wisps = _sample(lines)
    vertices = np.vstack((_shell(shell), _ribbons(wisps))).astype(np.float32)
    stride = STEPS + 1
    rows = np.r_[np.arange(COLUMNS), COLUMNS + 1 + 2 * np.arange(WISPS)]
    start = (rows[:, None] * stride + np.arange(STEPS)).ravel()
    quads = start[:, None] + np.array([0, stride, 1, 1, stride, stride + 1])
    faces = quads.reshape(-1, 3).astype(np.uint32)
    a, b, c = vertices[faces, :3].transpose(1, 0, 2)
    inward = np.sum(np.cross(b - a, c - a) * vertices[faces, 3:6].mean(axis=1), axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    return vertices, faces, _bake()
