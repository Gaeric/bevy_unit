"""Rebuild the two hair_.006 ringlets as deterministic root-to-tip curves."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _cards(model):
    scene = trimesh.load_scene(model, process=False)
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if mesh.visual.material.name == "hair_.006":
            mesh.apply_transform(transform)
            mesh.apply_scale(10.0)
            break
    else:
        raise ValueError(f"Missing hair_.006 in {model}")

    # Four overlapping ribbons per side. Recover the 52 x 5 ribbon with
    # the highest transverse resolution. Trimesh has flipped glTF V.
    p, uv = mesh.vertices, mesh.visual.uv
    i, j = mesh.edges.T
    graph = coo_matrix((np.ones_like(i), (i, j)), shape=(len(p), len(p)))
    _, component = connected_components(graph, directed=False)
    dense = np.bincount(component)[component] == 52 * 5
    for side in (-1, 1):
        ids = np.flatnonzero(dense & (p[:, 0] * side > 0))
        if len(ids) != 260:
            raise ValueError("Expected the HS2 52 by 5 curl ribbon on each side")
        rows = ids[np.argsort(uv[ids, 1])].reshape(52, 5)
        rows = np.take_along_axis(rows, np.argsort(uv[rows, 0], axis=1), axis=1)
        yield side, p[rows] * [side, 1, 1]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _ringlet(card, side, rng):
    # Work on +X, then mirror. Preserve the pin curl's changing radius
    # and pitch. Move the first turn forward to clear the ear lobe.
    spine = card.mean(axis=1)
    y = spine[:, 1].copy()
    spine[:, 0] += 0.021 * np.exp(-((y - 18.50) / 0.27) ** 2)
    spine[:, 2] += np.interp(y, [17.7, 18.15, 18.40, 18.65, 19.0],
                             [0.018, 0.027, 0.102, 0.081, 0.038])
    spine[0] = (0.816, 19.10, 0.034)
    spine[-1, 1] -= 0.024
    spine[:, 2] += side * 0.009 * np.sin(np.arange(len(spine)) * 0.18)
    width = card[:, -1] - card[:, 0]
    width[0] = (-0.016, 0.0, 0.15)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]
    arc /= arc[-1]
    guide = CubicSpline(arc, spine, bc_type="natural")
    cross = CubicSpline(arc, gaussian_filter1d(width, 1, axis=0, mode="nearest"))

    # Each small lock inherits a common position, drift and length. Keep
    # high-frequency noise out of the tangent used for anisotropic shading.
    locks, per_lock, samples = 34, 16, 76
    n = locks * per_lock
    group = np.repeat(np.arange(locks), per_lock)
    phase = rng.uniform(0, 2 * np.pi, (locks, 1))[group]
    # Overlap neighboring locks instead of assigning each a disjoint strip.
    spread = np.linspace(-0.41, 0.41, locks)[group, None] + rng.normal(0, 0.061, (n, 1))
    strand_phase = rng.uniform(0, 2 * np.pi, (n, 1))
    wisp = rng.random((n, 1)) < 0.038
    # Keep a substantial core through the second turn. A continuous length
    # distribution avoids the flat end of a clamped ribbon.
    length = 1 - 0.078 * rng.random((locks, 1))[group] ** 2 - 0.045 * rng.random((n, 1)) ** 2
    length -= wisp * rng.uniform(0.04, 0.19, (n, 1))
    s = length * np.linspace(0, 1, samples)
    center = guide(s)
    tangent = _unit(guide(s, 1))
    across = cross(s)
    normal = _unit(np.cross(tangent, across))
    # Fade ribbon thickness towards the ends while allowing individual
    # terminal fibers to loosen, without a single common cutoff plane.
    taper = np.interp(s, [0, 0.22, 0.6, 0.88, 1], [0.59, 0.71, 0.78, 0.56, 0.34])
    release = np.clip((s - 0.68) / 0.32, 0, 1) ** 2
    # A slow interchange of front/back and inner/outer fibers breaks up
    # parallel rows at the temples. Reduce wander inside the tight turns.
    lift = np.sin(np.pi * np.minimum(1.0, s / 0.44)) ** 2
    roll = phase + rng.uniform(10, 19, (locks, 1))[group] * s
    drift = 0.005 + 0.013 * lift + 0.009 * release
    lateral = spread * taper + (0.035 + 0.048 * lift) * np.cos(roll)
    thickness = rng.uniform(-0.009, 0.009, (locks, 1))[group]
    thickness += rng.normal(0, 0.0036, (n, 1))
    # Independent, low-frequency motion at the tips; only a few fibers
    # peel out from the last turn and continue on their own.
    flutter = strand_phase + rng.uniform(13, 22, (n, 1)) * s
    loose = 0.003 + 0.004 * lift + 0.010 * release + wisp * (0.007 * lift + 0.033 * release)
    result = center + lateral[..., None] * across
    result += (thickness + drift * np.sin(roll) + loose * np.sin(flutter))[..., None] * normal
    result += (loose * np.cos(flutter))[..., None] * _unit(across)
    return result * [side, 1, 1]


def build(model: Path) -> np.ndarray:
    """Return (1088, 76, 3) float32 curves in Bevy world space, +Y up."""
    rng = np.random.default_rng(61423)
    return np.concatenate([_ringlet(card, side, rng) for side, card in _cards(model)]).astype(
        np.float32
    )
