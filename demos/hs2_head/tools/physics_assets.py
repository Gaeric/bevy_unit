"""Read-only P0 geometry probes for the shipped HS2 assets, in metres."""

from collections import defaultdict
import json
import math
import struct


SKIRT = 'o_bot_skirt_tsk3_a'
TOP = 'o_top_nsknit_a'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y*w - z*v, z*u - x*w, x*v - y*u


def components(graph):
    seen = set()
    for start in graph:
        if start in seen:
            continue
        stack = [start]
        group = []
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                group.append(i)
                stack.extend(graph[i] - seen)
        yield sorted(group)


def topology(name, points, faces, cap_vertices=()):
    """Keep directed edge uses for winding; boundary degree uses undirected edges."""
    edges = defaultdict(list)
    graph = defaultdict(set)
    for i, face in enumerate(faces):
        for j in face:
            require(0 <= j < len(points), f'{name} face {i}: invalid index {j}')
        a, b, c = (points[j] for j in face)
        normal = cross([x-y for x, y in zip(b, a)], [x-y for x, y in zip(c, a)])
        require(any(normal), f'{name} face {i}: degenerate')
        for u, v in zip(face, face[1:] + face[:1]):
            edges[min(u, v), max(u, v)].append((i, u < v))
            graph[u].add(v)
            graph[v].add(u)
    require(len(graph) == len(points), f'{name}: unused vertices')
    boundary = defaultdict(set)
    cap_conflicts = []
    for (a, b), uses in edges.items():
        if len(uses) == 1:
            boundary[a].add(b)
            boundary[b].add(a)
        elif len(uses) > 2:
            raise ValueError(f'{name} edge {a}/{b}: non-manifold, uses {uses}')
        elif uses[0][1] == uses[1][1]:
            # realtime_cap.py orients individual shell faces by their normals.
            require(a in cap_vertices and b in cap_vertices,
                    f'{name} edge {a}/{b}: inconsistent winding, uses {uses}')
            cap_conflicts.append([a, b])
    for i, neighbors in boundary.items():
        require(len(neighbors) == 2, f'{name} vertex {i}: boundary degree {len(neighbors)}')
    return list(components(graph)), list(components(boundary)), cap_conflicts


def glb(data):
    require(len(data) >= 28, 'GLB: truncated header')
    magic, version, size, n, tag = struct.unpack_from('<4sIII4s', data)
    require((magic, version, size, tag) == (b'glTF', 2, len(data), b'JSON'), 'GLB: header/length')
    require(n + 28 <= size, 'GLB: truncated JSON chunk')
    doc = json.loads(data[20:20+n])
    length, tag = struct.unpack_from('<I4s', data, 20+n)
    require(tag == b'BIN\0' and length + n + 28 == size, 'GLB: BIN chunk length')
    used = doc['buffers'][0]['byteLength']
    require(0 <= length - used <= 3, 'GLB: buffer length')
    return doc, memoryview(data)[28+n:28+n+used]


def accessor(doc, data, index, kind):
    a = doc['accessors'][index]
    view = doc['bufferViews'][a['bufferView']]
    label = f'GLB accessor {index}'
    formats = {'VEC2': {5126: '<2f'}, 'VEC3': {5126: '<3f'},
               'SCALAR': {5121: '<B', 5123: '<H', 5125: '<I'}}
    require(a['type'] == kind and a['componentType'] in formats[kind] and 'sparse' not in a
            and view['buffer'] == 0, f'{label}: unsupported format')
    item = struct.Struct(formats[kind][a['componentType']])
    base, length = view.get('byteOffset', 0), view['byteLength']
    offset, stride, count = a.get('byteOffset', 0), view.get('byteStride', item.size), a['count']
    require(base >= 0 and base + length <= len(data) and count > 0 and offset >= 0
            and stride >= item.size and offset + (count-1)*stride + item.size <= length,
            f'{label}: outside buffer view')
    return [item.unpack_from(data, base + offset + i*stride) for i in range(count)]


def transform(node, p):
    # Scene-0 root TRS: scale, quaternion rotation, translation. No demo scale here.
    q = node.get('rotation', [0, 0, 0, 1])
    xyz = [x*s for x, s in zip(p, node.get('scale', [1]*3))]
    uv = cross(q[:3], xyz)
    uuv = cross(q[:3], uv)
    return tuple(t + x + 2*(q[3]*a + b)
                 for t, x, a, b in zip(node.get('translation', [0]*3), xyz, uv, uuv))


def garment(name, local, points, faces):
    def stats(label, vertices, triangles):
        parts, loops, _ = topology(f'{name} {label}', vertices, triangles)
        bounds = []
        for loop in loops:
            heights = [vertices[i][1] for i in loop]
            bounds.append(dict(vertices=len(loop), y_m=[min(heights), max(heights)]))
        return dict(vertices=len(vertices), triangles=len(triangles), components=len(parts),
                    boundaries=sorted(bounds, key=lambda b: b['y_m'], reverse=True))

    raw = stats('raw', points, faces)
    # Key before transformation. Never replace the original render index buffer.
    unique = {}
    remap = [unique.setdefault(p, len(unique)) for p in local]
    welded = [None] * len(unique)
    for i, j in enumerate(remap):
        welded[j] = points[i]
    mapped = [tuple(remap[i] for i in f) for f in faces]
    return dict(raw=raw, candidate=stats('candidate', welded, mapped))


def inspect_body(data):
    doc, buf = glb(data)
    result = {k: len(doc.get(k, [])) for k in ('nodes', 'skins', 'animations')}
    roots = [doc['nodes'][i] for i in doc['scenes'][0]['nodes']]
    for name in (SKIRT, TOP):
        nodes = [node for node in roots if node.get('name') == name]
        require(len(nodes) == 1 and 'matrix' not in nodes[0], f'{name}: expected one TRS root')
        node = nodes[0]
        prims = doc['meshes'][node['mesh']]['primitives']
        require(len(prims) == 1 and prims[0].get('mode', 4) == 4, f'{name}: expected triangles')
        prim = prims[0]
        local = accessor(doc, buf, prim['attributes']['POSITION'], 'VEC3')
        points = [transform(node, p) for p in local]
        for i, p in enumerate(points):
            require(all(map(math.isfinite, p)), f'{name} vertex {i}: non-finite')
        ids = [i for i, in accessor(doc, buf, prim['indices'], 'SCALAR')]
        require(len(ids) % 3 == 0, f'{name}: incomplete triangle')
        result[name] = garment(name, local, points, [ids[i:i+3] for i in range(0, len(ids), 3)])
    return result


def tail_section_stats(points, ids):
    # realtime_locks._tube: six perimeter samples plus a duplicate UV seam.
    centers, radii = [], []
    for start in range(0, len(ids), 7):
        ring = ids[start:start+7]
        require(len(ring) == 7 and points[ring[0]] == points[ring[-1]],
                f'tail vertex {ring[0]}: open ring seam')
        samples = [points[i] for i in ring[:-1]]
        center = tuple(sum(axis)/6 for axis in zip(*samples))
        centers.append(center)
        radii.append(max(math.dist(center, p) for p in samples))
    length = sum(math.dist(a, b) for a, b in zip(centers, centers[1:]))
    return dict(first_vertex=ids[0], rings=len(centers), length_m=length,
                radius_m=[min(radii), max(radii)])


def inspect_hair(data):
    require(len(data) >= 16, 'hair: truncated header')
    tag, nv, nf = struct.unpack_from('<8sII', data)
    require(tag == b'HS2R0001' and 0 < nv <= 65535 and 0 < nf <= 27331, 'hair: header')
    # Atlas, detail mip chain, transfer LUT and contact map (see REALTIME.md).
    end = 16 + 56*nv + 6*nf
    require(len(data) == end + 5591040 + 349524 + 8192 + 262144, 'hair: length mismatch')
    buf = memoryview(data)
    points, cap, tail = [], set(), set()
    for i, v in enumerate(struct.iter_unpack('<14f', buf[16:16+56*nv])):
        require(all(map(math.isfinite, v)), f'hair vertex {i}: non-finite')
        points.append(tuple(x / 10 for x in v[:3]))
        u, y = v[9:11]
        if v[13] >= 0 and y < .5:
            cap.add(i)
        elif v[13] >= 0 and .5 <= u < .75:
            tail.add(i)
    faces = struct.iter_unpack('<3H', buf[16+56*nv:end])
    parts, loops, conflicts = topology('hair', points, faces, cap)
    locks, wisps = [], []
    for part in parts:
        if tail.isdisjoint(part):
            continue
        require(tail.issuperset(part), f'tail component {part[0]} crosses atlas tiles')
        if len(part) == 2*17:  # _wisp emits a pair of vertices per point.
            wisps.append(part[0])
        else:
            locks.append(tail_section_stats(points, part))
    return dict(vertices=nv, triangles=nf, components=len(parts), boundaries=len(loops),
                cap_winding_edges=conflicts, tail_vertices=len(tail), locks=locks, wisps=wisps)
