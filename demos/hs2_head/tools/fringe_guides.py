"""Build independent world-space strand paths from the HS2 GLB's UV islands.

Requires numpy, scipy, trimesh and embreex. Coordinates include the demo's
10x scale, so one millimetre is 0.01 world units. Root comes first on each path.
"""

from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components


def _ribbons(mesh, tail):
    """Intersect each connected strip with transverse UV lines.

    Trimesh flips the glTF V coordinate. Hair_.002 starts at glTF V=1,
    hair_.005 at V=0.5. Normalize per island to handle repeated texture tiles.
    """
    uv = mesh.visual.uv
    _, groups = connected_components(trimesh.graph.edges_to_coo(mesh.edges), directed=False)
    edges = mesh.edges_unique
    u, v = uv.T
    levels = np.linspace(0.0035, 0.997, 58)
    for group in np.unique(groups):
        selected = groups == group
        span = np.ptp(v[selected])
        # Ignore the partial filler sheets and the collapsed UV in the tail.
        if span < (0.95 if tail else 0.45):
            continue
        t = (v - v[selected].min()) / span
        if not tail:
            t = 1.0 - t
        a, b = edges[selected[edges[:, 0]]].T
        row, idx = np.nonzero((t[a] <= levels[:, None]) != (t[b] <= levels[:, None]))
        p, q = a[idx], b[idx]
        f = (levels[row] - t[p]) / (t[q] - t[p])
        hits = mesh.vertices[p] + (mesh.vertices[q] - mesh.vertices[p]) * f[:, None]
        cross_u = u[p] + (u[q] - u[p]) * f
        order = np.lexsort((cross_u, row))
        start = np.searchsorted(row[order], np.arange(len(levels)))
        end = np.searchsorted(row[order], np.arange(len(levels)), side="right") - 1
        sides = hits[order[np.stack((start, end), axis=1)]]

        # Unequal UV spacing otherwise stretches the last few segments by 5x.
        steps = np.diff(sides.mean(axis=1), axis=0)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(steps, axis=1))]
        samples = np.linspace(0, arc[-1], 64)
        rails = np.stack([np.interp(samples, arc, a) for a in sides.reshape(-1, 6).T], axis=1)
        yield rails.reshape(-1, 2, 3)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _smooth(curves, sigma):
    # Linear end padding preserves endpoint tangents and the length of the cut.
    pad = np.pad(curves, ((0, 0), (4, 4), (0, 0)), mode="reflect", reflect_type="odd")
    return gaussian_filter1d(pad, sigma, axis=1)[:, 4:-4]


def _plant_bangs(guides, head):
    """Plant the roots just below Head_ and comb the first 30 mm outward."""
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    scene = EmbreeScene()
    TriangleMesh(scene, np.asarray(head.vertices, np.float32), np.asarray(head.faces, np.int32))
    center = np.float32([0.0, 19.28, -0.23])

    def surface(rays):
        directions = np.ascontiguousarray(rays.reshape(-1, 3), dtype=np.float32)
        origins = np.ascontiguousarray(np.broadcast_to(center, directions.shape))
        hits = scene.run(origins, directions, output=1)
        # Open boundary rays should not push a lock away from the face.
        distances = np.where(hits["primID"] >= 0, hits["tfar"], 0.0)
        return distances.reshape(*rays.shape[:2], 1)

    arc = np.linalg.norm(np.diff(guides, axis=1), axis=-1).cumsum(axis=1)
    arc = np.pad(arc, ((0, 0), (1, 0)))[:, :, None]
    radial = guides - center
    skin = surface(_unit(radial))
    gap = np.linalg.norm(radial, axis=2, keepdims=True) - skin
    # Restore clearance in the small number of strips embedded in the face.
    deficit = np.maximum(0, 0.009 - gap)
    gap += np.maximum(deficit, 1.12 * gaussian_filter1d(deficit, 1.1, axis=1))

    # The source cards float above the crown. Extend the parting toward the
    # back of the skull, staggering the follicles instead of forming a ridge.
    rng = np.random.default_rng(2277)
    reach = rng.uniform(0.06, 0.15, (len(guides), 1, 1))
    u = np.minimum(1, arc / 0.36)
    radial[:, :, 2:] -= reach * (1.0 - u * u * (3.0 - 2.0 * u))
    direction = _unit(radial)
    shell = surface(direction)
    emergence = 1.0 - np.maximum(0, 1.0 - arc / (0.17 + reach)) ** 2
    return center + direction * (shell - 0.004 + emergence * (gap + 0.004))


def _tie_tail(guides, tie):
    """Gather the ponytail inside the accessory before it fans outward."""
    center = tie.vertices.mean(axis=0)
    # The shortest principal axis of the tie points along the bundle.
    axis = np.linalg.eigh(np.cov(tie.vertices.T))[1][:, 0]
    if axis[2] > 0:
        axis = -axis
    # Blend into the gathered cap inside the band, then fan back out.
    relative = guides[:, 2:3] - center
    guide = relative - axis * (relative @ axis)[..., None]
    radius = np.linalg.norm(guide, axis=2, keepdims=True)
    core = guide * np.minimum(0.7, 0.074 / np.maximum(radius, 1e-6))
    root = center - axis * 0.028 + core
    # A short cubic joins the tie to the original comb direction.
    count = 7
    end = guides[:, count:count + 1]
    chord = np.linalg.norm(end - root, axis=2, keepdims=True)
    out_dir = _unit(guides[:, count + 1:count + 2] - guides[:, count - 1:count])
    control = root + axis * chord * 0.42
    exit_control = end - out_dir * chord * 0.33
    t = np.linspace(0, 1, count, endpoint=False)[None, :, None]
    guides[:, :count] = (
        (1 - t) ** 3 * root + 3 * (1 - t) ** 2 * t * control
        + 3 * (1 - t) * t * t * exit_control + t ** 3 * end
    )
    return guides


def _guides(mesh, tail, rng, support):
    rails = np.asarray(list(_ribbons(mesh, tail)))
    center = _smooth(rails.mean(axis=2), 1.05)
    across = _smooth(rails[:, :, 1] - rails[:, :, 0], 1.7)
    width = np.mean(np.linalg.norm(across, axis=-1), axis=1)
    # Allocate by physical width. Stratification keeps the parting covered
    # while each small lock can still acquire its own bend and depth.
    budget = 4900 if tail else 5250
    cumulative = np.cumsum(width ** 0.8)
    counts = np.diff(np.r_[0, np.rint(budget * cumulative / cumulative[-1]).astype(int)])
    ids = np.repeat(np.arange(len(rails)), counts)
    index = np.arange(budget) - np.repeat(np.cumsum(counts) - counts, counts)
    lateral = (index + rng.random(budget)) / counts[ids] - 0.5
    guides = center[ids] + lateral[:, None, None] * across[ids]
    normals = _unit(np.cross(np.gradient(center, axis=1), across))[ids]

    if not tail:
        # Fill narrow gaps in the fringe with a second layer of actual strands
        # interpolated between neighbouring locks, excluding the long temples.
        short = center[center[:, -1, 1] > 18.65]
        short = short[np.argsort(short[:, -1, 0])]
        x = short[:, -1, 0]
        targets = np.linspace(x[0], x[-1], 1450)
        lower = np.clip(np.searchsorted(x, targets) - 1, 0, len(x) - 2)
        amount = (targets - x[lower]) / (x[lower+1] - x[lower])
        backing = short[lower] + amount[:, None, None] * (short[lower+1] - short[lower])
        outward = _unit(backing - [0, 19.23, -0.03])
        guides = np.concatenate((guides, backing - 0.016 * outward))
        normals = np.concatenate((normals, outward))

    # A small ellipse in the perpendicular plane gives each tuft volume.
    # Correlated deviations give coherent locks without identical endpoints.
    n = len(guides)
    tangent = _unit(np.gradient(guides, axis=1))
    side = _unit(np.cross(tangent, normals))
    normal = _unit(np.cross(side, tangent))
    s = np.linspace(0.0, 1.0, guides.shape[1])[None, :, None]
    lock = np.arange(n) // (9 if tail else 13)

    def noise():
        return rng.normal(size=(n, 1, 1))

    phase = rng.uniform(0, 2 * np.pi, size=(n, 1, 1))
    curl = (1.1 + 0.24 * noise()) * (2 * np.pi * s) + phase
    loose = (rng.random((n, 1, 1)) < 0.018) * 2.5
    envelope = (0.30 + 0.70 * np.sin(s * 1.75)) * (1.0 + loose * s)
    depth = (0.024 if tail else 0.008) * envelope
    guides += depth * (0.72 * noise() + 0.42 * noise()[lock] + 0.47 * np.cos(curl)) * normal
    guides += depth * (0.32 * noise() + 0.50 * np.sin(curl)) * side
    guides = _smooth(guides, 1.05)
    guides = _tie_tail(guides, support) if tail else _plant_bangs(guides, support)

    # Sample each strand at its own length. Extrapolate along the terminal
    # tangent when longer than the guide instead of repeating its last point.
    arc = np.linalg.norm(np.diff(guides, axis=1), axis=-1).cumsum(axis=1)
    arc = np.pad(arc, ((0, 0), (1, 0)))
    spread = 0.105 if tail else np.where(guides[:, -1, 1] < 18.65, 0.046, 0.023)
    jitter = np.clip(0.76 * noise() + 0.65 * noise()[lock], -2.5, 2.5).ravel()
    length = arc[:, -1] + spread * (jitter + (0.0 if tail else 0.28))
    distances = length[:, None] * np.linspace(0, 1, 29 if tail else 22)
    row = np.arange(n)[:, None]
    base = np.clip((arc[:, None, :] <= distances[:, :, None]).sum(axis=2) - 1,
                   0, guides.shape[1] - 2)
    u = (distances - arc[row, base]) / np.maximum(arc[row, base+1] - arc[row, base], 1e-8)
    start = guides[row, base]
    result = start + (guides[row, base+1] - start) * u[:, :, None]
    return np.ascontiguousarray(result, dtype=np.float32)


def build(model: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (bangs, ponytail) as float32 arrays shaped (strands, samples, xyz)."""
    scene = trimesh.load_scene(model, process=False)
    meshes = {}
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        material = mesh.visual.material.name
        if material in ("hair_.005", "hair_.002", "Head_", "hair_.003"):
            mesh.apply_transform(transform)
            mesh.apply_scale(10.0)
            meshes[material] = mesh
    rng = np.random.default_rng(55206)
    bangs = _guides(meshes["hair_.005"], False, rng, meshes["Head_"])
    tail = _guides(meshes["hair_.002"], True, rng, meshes["hair_.003"])
    return bangs, tail
