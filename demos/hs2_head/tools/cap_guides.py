"""Comb the HS2 scalp into the existing ponytail tie, in demo world units.

Tested with numpy 2.3.5, scipy 1.17.0, trimesh 5.2.6 and embreex 4.4.0.post1.
"""

from pathlib import Path

import numpy as np
import trimesh
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull


# A half hairline follows the fringe, temple, ear and nape. These landmarks
# specify directions only. The root depth comes from the actual Head_ hull.
HAIRLINE = np.array([
    [0.00, 19.95, 0.56], [0.29, 19.84, 0.56], [0.51, 19.71, 0.50],
    [0.64, 19.50, 0.42], [0.72, 19.32, 0.33], [0.74, 19.19, 0.26],
    [0.76, 18.99, 0.21], [0.77, 18.85, 0.15], [0.77, 18.852, 0.00],
    [0.78, 19.045, -0.12], [0.78, 19.085, -0.25], [0.75, 19.037, -0.40],
    [0.68, 18.94, -0.51], [0.61, 18.68, -0.52], [0.51, 18.56, -0.54],
    [0.36, 18.44, -0.62], [0.16, 18.445, -0.70], [0.00, 18.455, -0.73],
])
CENTER = np.array([0.0, 19.28, -0.23])
SCALE = np.array([0.93, 1.02, 1.073])
COUNT, SAMPLES = 20480, 29


def _meshes(model):
    scene = trimesh.load_scene(model, process=False)
    parts = {}
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        label = mesh.visual.material.name
        if label in ("Head_", "hair_", "hair_.001", "hair_.003"):
            parts[label] = mesh.copy().apply_transform(transform).apply_scale(10)
    return parts


def _smooth(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def _anchor_roots(curves, head):
    # A convex envelope bridges the concave nape. Reproject each follicle
    # onto Head_ triangles and bury it 1 mm below the local tangent plane.
    scene = EmbreeScene()
    TriangleMesh(scene, np.ascontiguousarray(head.vertices, dtype=np.float32),
                 np.ascontiguousarray(head.faces, dtype=np.int32))
    roots = curves[:, 0]
    inward = (CENTER - roots).astype(np.float32)
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    hits = scene.run(roots - .12 * inward, inward, output=1)
    if np.any(hits["primID"] < 0) or np.any(hits["tfar"] > .21):
        raise ValueError("The cap hairline does not fit this Head_ mesh")
    normal = head.face_normals[hits["primID"]]
    incidence = np.abs(np.sum(normal * inward, axis=1))
    offset = hits["tfar"] - .12 + .01 / np.maximum(.5, incidence)
    weight = 1 - _smooth(np.arange(5) / 4)
    curves[:, :5] += offset[:, None, None] * inward[:, None, :] * weight[None, :, None]


def _directions(theta, phi, pole, up):
    radial = np.cos(phi)[..., None] * up
    radial[..., 0] += np.sin(phi)
    return np.cos(theta)[..., None] * pole + np.sin(theta)[..., None] * radial


def _envelope(vertices, directions, coords):
    # Ray/hull distance is the reciprocal of the largest signed plane
    # projection. Tabulate a symmetric surface once, then evaluate all
    # strands with cubic interpolation to avoid faceted silhouettes.
    planes = ConvexHull((vertices - CENTER) / SCALE).equations
    normals = planes[:, :3] / -planes[:, 3:]
    rays = directions.reshape(-1, 3)
    values = np.empty(len(rays))
    for i in range(0, len(rays), 512):
        batch = rays[i:i + 512]
        dots = np.einsum("ik,jk->ij", batch, normals)
        values[i:i + len(batch)] = 1.0 / dots.max(axis=1)
    field = gaussian_filter(values.reshape(directions.shape[:2]), 1.2)
    return map_coordinates(field, coords, order=3, mode="nearest")


def build(model: Path) -> np.ndarray:
    """Return independent root-to-tie centerlines, shape (20480, 29, 3)."""
    parts = _meshes(model)
    rng = np.random.default_rng(23087)
    tie = np.asarray(parts["hair_.003"].vertices).mean(axis=0)
    pole = (tie - CENTER) / SCALE
    pole[0] = 0.0
    tie_radius = np.linalg.norm(pole)
    pole /= tie_radius
    up = np.array([0.0, -pole[2], pole[1]])
    roots = (HAIRLINE - CENTER) / SCALE
    paths = np.r_[0, np.linalg.norm(np.diff(roots, axis=0), axis=1).cumsum()]
    paths /= paths[-1]
    # Distribute by hairline length, then fan out around the ear so the
    # temple locks sweep over the top of the helix, not through it.
    seed = 2 * (np.arange(COUNT) + rng.random(COUNT)) / COUNT - 1
    seed = seed[:, None]
    side = np.sign(seed)
    arc = np.abs(seed)
    # Bring the temples forward under the fringe and flatten the sideburn.
    # Keep the original arc coordinates for the crown and rear locks.
    temple = _smooth((arc - paths[2]) / (paths[4] - paths[2]))
    temple *= _smooth((paths[8] - arc) / (paths[8] - paths[7]))
    root = CubicSpline(paths, roots)(arc)
    offset = PchipInterpolator(paths[2:9], [
        [0, 0], [-.055, .09], [-.10, .19], [-.14, .205],
        [-.16, .175], [-.09, .125], [0, 0],
    ])(np.clip(arc, paths[2], paths[8]))
    root[..., 1:] += offset / SCALE[1:]
    phi0 = np.arctan2(root[..., 0], root @ up)
    theta0 = np.arccos((root @ pole) / np.linalg.norm(root, axis=-1))
    comb = PchipInterpolator(paths, [
        0, .32, .60, .86, 1.05, 1.22, 1.37, 1.50, 1.60,
        1.68, 1.79, 1.96, 2.21, 2.45, 2.66, 2.88, 3.03, np.pi,
    ])(arc)

    def random():
        return rng.random((COUNT, 1))

    # Stagger follicles along the scalp. Short wisps escape the gathered
    # bundle, with larger bends than the underlying combed strands.
    chance = random()
    wisp = chance < 0.014
    loose = wisp & (random() < 0.55)
    wisp |= chance < .014 + .055 * temple
    s = np.linspace(0, 1, SAMPLES)[None, :] * np.where(loose, .42 + .48 * random(), 1)
    theta0 += .015 * np.sin(63 * seed) - .12 * random() ** 2 - .26 * random() ** 14
    theta0 += temple * (.014 * np.sin(142 * seed) + .021 * wisp)
    depth = random()
    phase = 2 * np.pi * random()
    lock = 84 * seed + 1.5 * np.sin(23 * seed)
    wind = np.sin(np.pi * s)
    phi = side * (phi0 + (comb - phi0) * _smooth(s / .38))
    phi += wind * (.029 * np.sin(21 * seed + 3 * s) + .009 * np.sin(lock + 5 * s))
    phi += (.004 + .021 * wisp) * np.sin(10 * s + phase)
    theta = theta0 * (1 - s) + (.023 + .068 * np.sqrt(depth)) * s
    theta += .005 * np.sin(13 * s + phase) * wind

    # Use a spherical chart about the tie axis in scaled head space.
    grid = np.meshgrid(np.linspace(0, 2.25, 100), np.linspace(0, np.pi, 136), indexing="ij")
    rays = _directions(*grid, pole, up)
    coords = np.stack((theta * (99 / 2.25), np.arccos(np.cos(phi)) * (135 / np.pi)))
    head = np.asarray(parts["Head_"].vertices)
    # Exclude the protruding ears from the scalp fit.
    skull = head[(np.abs(head[:, 0]) < .77) | (head[:, 1] > 19.07)]
    skin = _envelope(skull, rays, coords)
    inner = _envelope(parts["hair_"].vertices, rays, coords)
    outer = _envelope(parts["hair_.001"].vertices, rays, coords)
    shell = np.maximum(skin + .05, .27 * inner + .73 * outer)

    # A continuous underlayer, broad lock ridges and individual fiber bends
    # keep the contour full without reproducing the source card boundaries.
    height = (shell - skin) * (.42 + .60 * depth)
    height += .009 * np.sin(lock + 4 * s) + .006 * np.sin(35 * seed - 3 * s)
    height += .003 * np.sin(15 * s + phase)
    height += wisp * (.014 + .068 * random()) * np.sin(np.pi * s) ** 2
    emergence = _smooth(s / (.13 + .095 * random()))
    radius = skin - .004 + emergence * (height + .004)
    gather = _smooth((s - .78) / .22)
    radius += gather * (tie_radius + .014 - radius)
    result = CENTER + SCALE * radius[..., None] * _directions(theta, phi, pole, up)
    result[..., 0] += tie[0] * gather
    result = result.astype(np.float32)
    _anchor_roots(result, parts["Head_"])
    return result
