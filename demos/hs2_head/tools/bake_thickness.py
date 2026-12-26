"""Estimate local skin thickness for Head_ from its own geometry.

    python -m pip install numpy scipy pillow trimesh embreex
    python demos/hs2_head/tools/bake_thickness.py

The PNG is linear L8, in the GLB's TEXCOORD_0 convention. Decode R * 32 mm.
White also covers missing exits and unused UVs. This is an offline shape
estimate for transmission, not a measurement of individual tissue layers.
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


ASSETS = Path(__file__).resolve().parents[3] / "assets" / "materials"
LIMIT_MM = 32.0
BIAS_MM = 0.01


def load_head(path):
    scene = trimesh.load_scene(path, process=False)
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if mesh.visual.material.name == "Head_":
            # Use glTF metres including the node scale, before demo magnification.
            mesh.apply_transform(transform)
            mesh.apply_scale(1000.0)
            # Centre the mesh for numerical precision in millimetres.
            mesh.apply_translation(-mesh.bounds.mean(axis=0))
            return mesh
    raise ValueError(f"No Head_ primitive in {path}")


def bvh(vertices, faces):
    scene = EmbreeScene()
    TriangleMesh(scene, np.ascontiguousarray(vertices, dtype=np.float32),
                 np.ascontiguousarray(faces, dtype=np.int32))
    return scene


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def rasterize(mesh, size):
    # Cast orthographic rays at UV triangles to obtain faces and barycentrics.
    # Trimesh flips glTF V on import, so undo that flip for top-down PNG rows.
    uv = mesh.visual.uv.copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    scene = bvh(np.column_stack((uv, np.zeros(len(uv)))), mesh.faces)
    y, x = np.indices((size, size), dtype=np.float32).reshape(2, -1)
    origins = np.column_stack(((x + .5) / size, (y + .5) / size, np.ones_like(x)))
    directions = np.zeros_like(origins)
    directions[:, 2] = -1
    hits = scene.run(origins, directions, output=1)
    mask = hits["primID"] >= 0
    face = hits["primID"][mask]
    u, v = hits["u"][mask], hits["v"][mask]
    weights = np.column_stack((1.0 - u - v, u, v))

    def interpolate(attributes):
        corners = np.asarray(attributes, dtype=np.float32)[mesh.faces[face]]
        return np.einsum("ij,ijk->ik", weights, corners)

    return mask.reshape(size, size), face, interpolate(mesh.vertices), unit(
        interpolate(mesh.vertex_normals)
    )


def thickness(mesh, face, position, normal):
    """Trace a low-discrepancy inward cone and reject non-exit intersections."""
    scene = bvh(mesh.vertices, mesh.faces)
    plane = np.asarray(mesh.face_normals, dtype=np.float32)
    # Offset along the geometric normal to stay inside the emitting triangle.
    origins = position - BIAS_MM * plane[face]
    axis = np.zeros_like(normal)
    axis[:, 1] = 1.0
    axis[np.abs(normal[:, 1]) > .95] = (0, 0, 1)
    tangent = unit(np.cross(normal, axis))
    bitangent = np.cross(normal, tangent)

    # A robust low percentile favours nearby exits over distant ones, while
    # a few self-intersections at folds cannot create bright pinholes.
    count = 41
    rank = 8
    cosines = np.linspace(1.0, 0.5, count, dtype=np.float32)
    # Rays travel farther than the slab thickness at oblique angles. Trace
    # beyond the encoding limit so the last few millimetres are preserved.
    ray_limit = (LIMIT_MM - BIAS_MM) / cosines[rank]
    lengths = np.full((len(position), count), ray_limit, dtype=np.float32)
    for i, cosine in enumerate(cosines):
        angle = np.float32(i * np.pi * (3.0 - np.sqrt(5.0)))
        radial = tangent * np.cos(angle) + bitangent * np.sin(angle)
        rays = -normal * cosine + radial * np.sqrt(1.0 - cosine * cosine)
        distances = np.full(len(rays), ray_limit, dtype=np.float32)
        hit = scene.run(origins, rays, dists=distances, output=1)
        target = hit["primID"]
        exits = (target >= 0) & (target != face) & (dot(plane[target], rays) > 0)
        lengths[exits, i] = hit["tfar"][exits]
    lengths.partition(rank, axis=1)
    d = lengths[:, rank]
    # Undo angular bias for parallel surfaces (distance along ray = d/cos).
    # Missing hits at openings in this non-watertight mesh stay entirely opaque.
    return np.where(d < ray_limit, d * cosines[rank] + BIAS_MM, LIMIT_MM)


def verify_slabs():
    """Check metric calibration and saturation with a known exit plane."""
    for width in (1, 5, 16, 28, 31, 100):
        box = trimesh.creation.box((500, 500, width))
        face = np.argmax(box.face_normals[:, 2])
        result = thickness(box, np.int32([face]), np.float32([box.triangles_center[face]]),
                           np.float32([box.face_normals[face]]))
        np.testing.assert_allclose(result, [min(width, LIMIT_MM)], atol=0.01)
    print("PASS slab thickness 1, 5, 16, 28, 31 mm and 100 mm saturation")


def bake(path, output, size, check=False):
    mesh = load_head(path)
    valid, face, position, normal = rasterize(mesh, size)
    values = thickness(mesh, face, position, normal)
    raw = np.full(valid.shape, LIMIT_MM, dtype=np.float32)
    raw[valid] = values
    # Extend only a small border outside the UV islands. Bilinear sampling
    # beside a seam should see the adjacent surface value, not opaque white.
    distance, nearest = distance_transform_edt(~valid, return_indices=True)
    padded = raw[tuple(nearest)]
    filtered = gaussian_filter(padded, sigma=size / 1024.0)
    filtered[distance > 4 * size / 1024] = LIMIT_MM
    encoded = np.rint(255.0 * np.clip(filtered / LIMIT_MM, 0, 1)).astype(np.uint8)
    if check:
        verify_slabs()
        with Image.open(output) as reference:
            np.testing.assert_array_equal(encoded, np.asarray(reference))
        mm = encoded[valid].astype(np.float32) * (LIMIT_MM / 255)
        for name, region in (("ear", np.abs(position[:, 0]) > 85),
                             ("nose tip", position[:, 2] > 94)):
            print(name, "median mm", round(float(np.median(mm[region])), 2))
        print("PASS byte-for-byte repeat bake")
    else:
        Image.fromarray(encoded).save(output)
    print(f"{output}  {size}x{size}  {len(values)} covered texels")
    print("Head extent in mm:", mesh.extents.round(2))
    print("Covered thickness percentiles (1, 5, 10, 50, 95) in mm:",
          np.percentile(filtered[valid], [1, 5, 10, 50, 95]).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ASSETS / "hs2_body_greybox_mini_2.glb")
    parser.add_argument("--output", type=Path, default=ASSETS / "skin_thickness.png")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--check", action="store_true", help="Compare to the saved map without replacing it")
    args = parser.parse_args()
    bake(args.model, args.output, args.size, args.check)
