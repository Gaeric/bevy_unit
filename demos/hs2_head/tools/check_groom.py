"""Check the on-disk HS2 groom against the GLB, without starting Bevy.

Requires numpy, scipy, trimesh and embreex. Distances are for the piecewise
linear centerlines, before camera-facing ribbon expansion.
"""

import argparse
from pathlib import Path
import struct

import numpy as np
import trimesh
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.spatial import cKDTree


ASSETS = Path(__file__).resolve().parents[3] / "assets" / "materials"
MM = 100.0  # World units include the demo's 10x glTF scale.


def read_curves(path):
    data = memoryview(path.read_bytes())
    if data[:8] != b"HS2G0001":
        raise ValueError("Invalid HS2 groom header")
    data = data[8:]
    groups = {}
    for label in ("cap", "bangs", "tail", "curls"):
        if len(data) < 8:
            raise ValueError(f"{label}: missing counts")
        count, samples = struct.unpack_from("<II", data)
        size = count * samples * 6
        if not 1 <= count <= 100_000 or not 2 <= samples <= 256 or len(data) < size + 8:
            raise ValueError(f"{label}: invalid group size")
        packed = np.frombuffer(data[8:8 + size], dtype="<i2").reshape(count, samples, 3)
        data = data[8 + size:]
        if len(np.unique(packed.reshape(count, -1), axis=0)) != count:
            raise ValueError(f"{label}: duplicate strands")
        # Match the Rust decoder including float32 rounding.
        points = packed.astype(np.float32) * np.float32(.0001)
        points[..., 1] += 18
        steps = np.linalg.norm(np.diff(points, axis=1), axis=-1)
        if not np.all(steps > 0):
            raise ValueError(f"{label}: coincident samples")
        lengths = steps.sum(axis=1) * MM
        print(f"{label:6} {count:5} strands x {samples:2} points, length min/median/max "
              f"{lengths.min():.2f}/{np.median(lengths):.2f}/{lengths.max():.2f} mm")
        groups[label] = points
    if len(data):
        raise ValueError(f"Unexpected trailing bytes: {len(data)}")
    print(f"Total: {sum(len(g) for g in groups.values())} strands, "
          f"{sum(g.size // 3 for g in groups.values())} points")
    return groups


def geometry(path):
    scene = trimesh.load_scene(path, process=False)
    meshes = {}
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        label = mesh.visual.material.name
        if label in ("Head_", "Torso_", "hair_.003"):
            meshes[label] = mesh.copy().apply_transform(transform).apply_scale(10)
    return meshes


def intersections(groups, mesh):
    scene = EmbreeScene()
    TriangleMesh(scene, np.ascontiguousarray(mesh.vertices, dtype=np.float32),
                 np.ascontiguousarray(mesh.faces, dtype=np.int32))
    for label, curves in groups.items():
        start = np.ascontiguousarray(curves[:, :-1].reshape(-1, 3))
        delta = np.diff(curves, axis=1).reshape(-1, 3)
        hit = scene.run(start, delta, dists=np.ones(len(start), np.float32), output=1)
        ids = np.flatnonzero(hit["primID"] >= 0)
        strand, segment = np.divmod(ids, curves.shape[1] - 1)
        yield label, curves, strand, segment, ids, hit, delta, scene


def check_head(groups, head):
    # The root zones are distances along the fiber, not depths in the skin.
    root_zone_mm = {"cap": 20, "bangs": 10}
    for label, curves, strand, seg, ids, hit, delta, scene in intersections(groups, head):
        counts = np.bincount(strand, minlength=len(curves))
        if label not in root_zone_mm:
            print(f"{label:6} head intersections: {np.count_nonzero(counts)} strands")
            if np.any(counts):
                raise ValueError(f"{label}: head penetration")
            continue
        if len(ids) == 0:
            raise ValueError(f"{label}: no roots cross the scalp")
        # A reverse ray also detects repeated crossings within one segment.
        end = curves[strand, seg + 1]
        back = scene.run(end, -delta[ids], dists=np.ones(len(ids), np.float32), output=1)
        t = hit["tfar"][ids]
        step = np.linalg.norm(delta, axis=1)
        length = step.reshape(len(curves), -1).cumsum(axis=1)
        distance = MM * (length[strand, seg] - step[ids] * (1 - t))
        normal = head.face_normals[hit["primID"][ids]]
        valid = (np.sum(normal * delta[ids], axis=1) > 0) & (distance <= root_zone_mm[label])
        valid &= (back["primID"] >= 0) & (np.abs(1 - back["tfar"] - t) * step[ids] < 1e-5)
        only_root = (counts == 1) & (np.bincount(strand[valid], minlength=len(curves)) == 1)
        print(f"{label:6} single outward root exit: {only_root.sum()}/{len(curves)} strands, "
              f"farthest along strand {distance.max(initial=0):.2f} mm")
        if not np.all(only_root):
            raise ValueError(f"{label}: missing, late or repeated scalp crossing")


def check_tie(groups, tie):
    # The accessory is an open mesh with an end cap. A hit at the join is
    # expected. Multiple triangles may be crossed by the same strand.
    for label, curves, strand, seg, *_ in intersections(groups, tie):
        touched = np.bincount(strand, minlength=len(curves)) > 0
        if label == "cap":
            ends = curves[:, -1]
            gathered = np.all((ends >= tie.bounds[0]) & (ends <= tie.bounds[1]), axis=1)
            print(f"cap    tie contact: {touched.sum()}/{len(curves)} strands, "
                  f"{(~gathered).sum()} loose ends outside tie bounds")
            if not gathered.any() or np.any(touched != gathered) or np.any(seg < curves.shape[1] - 4):
                raise ValueError("Cap and tie do not meet at the gathered ends")
        elif label == "tail":
            print(f"tail   tie contact: {touched.sum()}/{len(curves)} strands")
            if not touched.all() or np.any(seg != 0):
                raise ValueError("Tail and tie should meet only at the roots")
        elif touched.any():
            raise ValueError(f"{label}: unexpected tie intersection")


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def clearance(curves, triangles):
    """Minimum segment/triangle distance after ruling out intersections."""
    start = curves[:, :-1].reshape(-1, 3).astype(float)
    end = curves[:, 1:].reshape(-1, 3).astype(float)
    mid = (start + end) / 2
    center = triangles.mean(axis=1)
    # A vertex pair gives an upper bound. Bounding spheres conservatively
    # prune triangle/segment pairs that cannot improve that bound.
    best = cKDTree(curves.reshape(-1, 3)).query(triangles.reshape(-1, 3))[0].min()
    radii = np.linalg.norm(triangles - center[:, None], axis=2).max(axis=1)
    radius = np.linalg.norm(mid - start, axis=1).max()
    pairs = cKDTree(mid).query_ball_point(center, radii + radius + best)
    triangles = np.repeat(triangles, [len(row) for row in pairs], axis=0)
    ids = np.concatenate(pairs).astype(int)
    a, b = start[ids], end[ids]
    for endpoint in (a, b):
        closest = trimesh.triangles.closest_point(triangles, endpoint)
        best = min(best, np.linalg.norm(closest - endpoint, axis=1).min())
    # The remaining minima are between each triangle edge and the segment.
    u = b - a
    for i in range(3):
        v = triangles[:, (i + 1) % 3] - triangles[:, i]
        d = triangles[:, i] - a
        t = np.clip(dot(d, u) / dot(u, u), 0, 1)
        best = min(best, np.linalg.norm(d - t[:, None] * u, axis=1).min())
        n = np.cross(u, v)
        n2 = dot(n, n)
        s, t = dot(np.cross(d, v), n), dot(np.cross(d, u), n)
        interior = (s > 0) & (s < n2) & (t > 0) & (t < n2)
        if interior.any():
            gap = np.abs(dot(d, n)[interior]) / np.sqrt(n2[interior])
            best = min(best, gap.min())
    return best * MM


def check(model, groom):
    groups = read_curves(groom)
    meshes = geometry(model)
    head = meshes["Head_"]
    check_head(groups, head)
    for label, _, strand, *_ in intersections(groups, meshes["Torso_"]):
        if len(strand):
            raise ValueError(f"{label}: {len(np.unique(strand))} strands intersect torso")
    print("Torso intersections: 0 strands")
    check_tie(groups, meshes["hair_.003"])
    # Ear regions use mirrored world-space boxes on this particular GLB.
    # Include whole triangles touching the boxes, including the ear base.
    curls = groups["curls"]
    for side in (-1, 1):
        points = curls[curls[:, 0, 0] * side > 0]
        triangles = np.asarray(head.triangles)
        mirrored = triangles * [side, 1, 1]
        ear = np.all((mirrored.max(axis=1) >= [.72, 18.31, -.56]) &
                     (mirrored.min(axis=1) <= [1., 19.04, -.075]), axis=1)
        if not len(points) or not ear.any():
            raise ValueError(f"Missing curls or ear triangles on {side:+d}X side")
        gap = clearance(points, triangles[ear])
        if not np.isfinite(gap) or gap <= 0:
            raise ValueError(f"Invalid curl clearance on {side:+d}X side")
        print(f"curls  {side:+d}X: {len(points)} strands, minimum ear-region clearance {gap:.3f} mm")
    print("PASS: packed HS2 groom geometry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ASSETS / "hs2_body_greybox_mini_2.glb")
    parser.add_argument("--groom", type=Path, default=ASSETS / "hs2_groom.bin")
    args = parser.parse_args()
    check(args.model, args.groom)
