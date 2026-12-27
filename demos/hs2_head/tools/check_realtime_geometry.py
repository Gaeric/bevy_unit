"""Check the shipped realtime hair triangles against the HS2 body and packed tie.

Uses the same units, ear regions and Embree queries as check_groom.py.
Checks include the full geometry, even where alpha would discard a fragment.
"""

import argparse
from pathlib import Path
import struct

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from check_groom import ASSETS, clearance, geometry, intersections


def read_mesh(path):
    data = path.read_bytes()
    if len(data) < 16:
        raise ValueError("Truncated realtime hair header")
    tag, nv, nf = struct.unpack_from("<8sII", data)
    if tag != b"HS2R0001" or not 0 < nv < 65536 or not nf:
        raise ValueError("Invalid realtime hair header")
    v = np.frombuffer(data, "<f4", nv * 14, offset=16).reshape(nv, 14)
    f = np.frombuffer(data, "<u2", nf * 3, offset=16 + nv * 56).reshape(nf, 3)
    if f.max() >= nv or not np.isfinite(v).all():
        raise ValueError("Invalid vertex or index data")

    # Only tile boundaries matter here. Inset and local UVs can change.
    u, y = v[:, 9:11].T
    part = np.select([v[:, 13] < 0, y < .5, u < .5, u < .75],
                     ["tie", "cap", "bangs", "tail"], default="curls")
    if (part[f] != part[f[:, :1]]).any():
        raise ValueError("A triangle spans multiple hair parts")
    meshes = {}
    for name in ("cap", "bangs", "curls", "tail", "tie"):
        faces = f[part[f[:, 0]] == name]
        mesh = trimesh.Trimesh(vertices=v[:, :3], faces=faces, process=False)
        if not len(faces) or not np.all(mesh.area_faces > 0):
            raise ValueError(f"{name}: missing or degenerate triangles")
        meshes[name] = mesh

    # Detail V follows growth even on wisps using constant atlas UVs.
    # Normalize each connected lock independently of its texture repeat.
    i, j = np.concatenate([m.edges_unique for m in meshes.values()]).T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(nv, nv))
    count, labels = connected_components(graph, directed=False)
    ends = np.zeros(count)
    np.maximum.at(ends, labels, v[:, 12])
    return meshes, v[:, 12] / np.maximum(ends[labels], 1e-8)


def segments(mesh):
    return np.asarray(mesh.vertices[mesh.edges_unique], dtype=np.float32)


def contact(hair, target, growth):
    # Check both directions: a body edge may pierce a large hair triangle
    # without any of that triangle's edges hitting the body.
    def cast(edges, mesh):
        _, _, ids, _, _, hit, *_ = next(intersections({"edges": segments(edges)}, mesh))
        return ids, hit

    i, hit = cast(hair, target)
    a, b = growth[hair.edges_unique[i]].T
    along = a + hit["tfar"][i] * (b - a)
    j, hit = cast(target, hair)
    a, b, c = growth[hair.faces[hit["primID"][j]]].T
    reverse = a + hit["u"][j] * (b - a) + hit["v"][j] * (c - a)
    return np.r_[along, reverse], f"{len(i)}/{len(j)}"


def ears(curls, head):
    # Test both sets of edges for the minimum triangle-to-triangle distance.
    for side in (-1, 1):
        tri = head.triangles * [side, 1, 1]
        mask = np.all((tri.max(axis=1) >= [.72, 18.31, -.56]) &
                      (tri.min(axis=1) <= [1., 19.04, -.075]), axis=1)
        ear = head.submesh([mask], append=True, repair=False)
        lock = curls.submesh([curls.triangles_center[:, 0] * side > 0], append=True, repair=False)
        gap = min(clearance(segments(lock), ear.triangles),
                  clearance(segments(ear), lock.triangles))
        print(f"curls {side:+d}X ear-region clearance: {gap:.3f} mm")
        if not np.isfinite(gap) or gap <= 0:
            raise ValueError(f"Invalid clearance on {side:+d}X side")


def check(model, asset):
    hair, growth = read_mesh(asset)
    body = geometry(model)
    if not np.array_equal(hair["tie"].triangles, body["hair_.003"].triangles.astype(np.float32)):
        raise ValueError("Packed tie does not match the model")
    targets = {"head": body["Head_"], "torso": body["Torso_"], "tie": hair["tie"]}
    # Only the root or tip tenth of a lock may cross at an intended join.
    joins = {("cap", "head"): "root", ("bangs", "head"): "root",
             ("tail", "tie"): "root", ("cap", "tie"): "tip"}
    print("Intersecting edges (hair/target), including UV seams")
    for name, part in hair.items():
        print(f"{name:6} {len(part.edges_unique):5} edges", end="")
        for label, target in targets.items():
            if part is target:
                continue
            pos, counts = contact(part, target, growth)
            print(f"   {label} {counts}", end="")
            join = joins.get((name, label))
            if join:
                offset = pos if join == "root" else 1 - pos
                if not len(pos) or offset.max() > .1:
                    raise ValueError(f"{name}/{label}: missing or misplaced {join} contact")
                print(f" ({join} {offset.max():.1%})", end="")
            elif len(pos):
                raise ValueError(f"{name}/{label}: unexpected contact")
        print()
    ears(hair["curls"], body["Head_"])
    print("PASS: packed HS2 realtime hair geometry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ASSETS / "hs2_body_greybox_mini_2.glb")
    parser.add_argument("--asset", type=Path, default=ASSETS / "hs2_realtime.bin")
    args = parser.parse_args()
    check(args.model, args.asset)
