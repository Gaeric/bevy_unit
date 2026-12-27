"""Offline hair proximity on Head_ in glTF TEXCOORD_0, linear L8."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from bake_thickness import bvh, rasterize, unit
from check_groom import ASSETS, geometry


SIZE = 512
RADIUS = .45
SAMPLES = 48


def bake(vertices, faces):
    """Return cosine-weighted occlusion by the static hair envelope.

    The proxy triangles are opaque here, including the card ends. This is a
    soft local visibility term, independent of the direct light direction.
    """
    head = geometry(ASSETS / "hs2_body_greybox_mini_2.glb")["Head_"]
    valid, _, points, normal = rasterize(head, SIZE)
    scene = bvh(vertices[:, :3], faces)
    axis = np.zeros_like(normal)
    axis[:, 1] = 1
    axis[np.abs(normal[:, 1]) > .95] = (0, 0, 1)
    tangent = unit(np.cross(normal, axis))
    bitangent = np.cross(normal, tangent)
    origins = points + .0002 * normal
    # A deterministic per-texel rotation decorrelates neighboring estimates.
    # Uniform area on the disk lifts to cosine-weighted solid angle.
    rng = np.random.default_rng(4472)
    phase = rng.uniform(0, 2 * np.pi, len(points)).astype(np.float32)
    result = np.zeros(len(points), dtype=np.float32)
    for i in range(SAMPLES):
        angle = phase + np.float32(i * np.pi * (3 - np.sqrt(5)))
        radial = tangent * np.cos(angle)[:, None] + bitangent * np.sin(angle)[:, None]
        radius2 = np.float32((i + .5) / SAMPLES)
        rays = normal * np.sqrt(1 - radius2) + radial * np.sqrt(radius2)
        limit = np.full(len(points), RADIUS, dtype=np.float32)
        hit = scene.run(origins, np.ascontiguousarray(rays, np.float32), dists=limit, output=1)
        # Smooth first-hit falloff, with zero derivative at both endpoints.
        t = np.where(hit["primID"] >= 0, hit["tfar"] / RADIUS, 1)
        result += (1 - t)**2 * (1 + 2 * t)
    raw = np.zeros(valid.shape, dtype=np.float32)
    raw[valid] = result / SAMPLES
    # Dilate before filtering to preserve the values at UV seams.
    distance, nearest = distance_transform_edt(~valid, return_indices=True)
    filtered = gaussian_filter(raw[tuple(nearest)], sigma=1.12)
    filtered[distance > 3] = 0
    return np.rint(255 * np.clip(filtered, 0, 1)).astype(np.uint8)
