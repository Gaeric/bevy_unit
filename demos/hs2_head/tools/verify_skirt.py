"""C1: verify the shipped skirt's candidate binding, without a solver or renderer."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import physics_assets as geo
from physics_assets import SKIRT, require
import verify_physics as p0


@dataclass(frozen=True)
class RenderMesh:
    local: tuple
    points_m: tuple
    triangles: tuple


@dataclass(frozen=True)
class SkirtMap:
    """Zero-based IDs. Boundary tuples are sets in ID order, not traversals."""
    render_to_particle: tuple
    rest_m: tuple
    particle_triangles: tuple
    waist: tuple
    hem: tuple

    def render_positions(self, particles_m):
        """Only expand POSITION; keep all original attribute slots and indices."""
        require(len(particles_m) == len(self.rest_m), 'wrong particle count')
        return tuple(particles_m[j] for j in self.render_to_particle)


def read_skirt(blob):
    doc, buf = geo.glb(blob)
    roots = (doc['nodes'][i] for i in doc['scenes'][0]['nodes'])
    nodes = [n for n in roots if n.get('name') == SKIRT]
    require(len(nodes) == 1 and 'matrix' not in nodes[0], f'{SKIRT}: expected one TRS root')
    node = nodes[0]
    prims = doc['meshes'][node['mesh']]['primitives']
    require(len(prims) == 1 and prims[0].get('mode', 4) == 4, f'{SKIRT}: expected triangles')
    prim = prims[0]
    local = tuple(geo.accessor(doc, buf, prim['attributes']['POSITION'], 'VEC3'))
    ids = tuple(i for i, in geo.accessor(doc, buf, prim['indices'], 'SCALAR'))
    require(len(ids) % 3 == 0, f'{SKIRT}: incomplete triangle')
    faces = tuple(ids[i:i+3] for i in range(0, len(ids), 3))
    return RenderMesh(local, tuple(geo.transform(node, p) for p in local), faces)


def build_map(mesh):
    # Exact local equality only for this garment, before node TRS or rounding.
    ids = {}
    rest = []
    for key, point in zip(mesh.local, mesh.points_m, strict=True):
        if key not in ids:
            ids[key] = len(rest)
            rest.append(point)
    remap = tuple(ids[key] for key in mesh.local)
    faces = tuple(tuple(remap[i] for i in face) for face in mesh.triangles)
    parts, rings, _ = geo.topology('skirt particles', rest, faces)
    require(len(parts) == 1 and len(rings) == 2,
            f'expected one skirt with two boundaries, got {len(parts)} parts, {len(rings)} rings')
    waist, hem = sorted(rings, key=lambda ring: min(rest[i][1] for i in ring), reverse=True)
    require(min(rest[i][1] for i in waist) > max(rest[i][1] for i in hem),
            'skirt boundaries overlap in height')
    return SkirtMap(remap, tuple(rest), faces, tuple(waist), tuple(hem))


def check_seams(mesh, binding):
    """Equal local positions iff equal IDs, even if a split particle sits at rest."""
    ids = binding.render_to_particle
    require(len(ids) == len(mesh.local), 'incomplete render map')
    first_position, first_id = {}, {}
    pairs = []
    for i, (key, j) in enumerate(zip(mesh.local, ids)):
        require(type(j) is int and 0 <= j < len(binding.rest_m), f'vertex {i}: invalid particle {j}')
        a = first_position.setdefault(key, i)
        b = first_id.setdefault(j, i)
        require(ids[a] == j, f'split seam vertices {a}/{i}: particles {ids[a]}/{j}')
        require(mesh.local[b] == key, f'false weld vertices {b}/{i}: particle {j}')
        if a != i:
            pairs.append((a, i))
    require(len(first_id) == len(binding.rest_m), 'unused skirt particles')
    return pairs


def area_m2(a, b, c):
    ab = [x-y for x, y in zip(b, a)]
    ac = [x-y for x, y in zip(c, a)]
    return math.hypot(*geo.cross(ab, ac)) / 2


def check_faces(mesh, binding):
    areas = []
    for i, (face, mapped) in enumerate(zip(mesh.triangles, binding.particle_triangles, strict=True)):
        original = tuple(mesh.points_m[k] for k in face)
        candidate = tuple(binding.rest_m[j] for j in mapped)
        area = area_m2(*original)
        actual = area_m2(*candidate)
        require(math.isfinite(area) and 0 < area == actual,
                f'face {i}: expected {area} m², got {actual} m²')
        require(original == candidate, f'face {i}: changed corner order {face} -> {mapped}')
        areas.append(area)
    return dict(total_m2=math.fsum(areas), min_m2=min(areas), min_face=areas.index(min(areas)),
                max_m2=max(areas), max_face=areas.index(max(areas)))


def check_positions(label, actual, expected, pairs, tolerance):
    require(len(actual) == len(expected), f'{label}: incomplete render positions')
    for a, b in pairs:
        require(actual[a] == actual[b], f'{label}: seam gap vertices {a}/{b}')
    errors = []
    for i, (p, q) in enumerate(zip(actual, expected)):
        error = math.dist(p, q)
        require(error <= tolerance, f'{label} vertex {i}: expected {q}, got {p} m')
        errors.append(error)
    return dict(max_error_m=max(errors), worst_vertex=errors.index(max(errors)),
                max_seam_gap_m=max(math.dist(actual[a], actual[b]) for a, b in pairs))


# P0 waist above 1.397 m, hem below 1.236 m. Quadratic x displacement
# below 1.39 m gives at least 23 mm at the hem. Allow f64 regrouping only.
BEND_TOL_M = 1e-12


def verify(mesh, binding):
    pairs = check_seams(mesh, binding)
    require(len(pairs) == 22, f'expected 22 skirt seam pairs, got {len(pairs)}')
    areas = check_faces(mesh, binding)
    rest = check_positions('rest', binding.render_positions(binding.rest_m), mesh.points_m, pairs, 0)

    bent = [(x + max(0, 1.39-y)**2, y, z) for x, y, z in binding.rest_m]
    # Independent of particle numbering: evaluate the polynomial on GLB vertices.
    expected = [(x if y >= 1.39 else x + y*y - 2.78*y + 1.9321, y, z)
                for x, y, z in mesh.points_m]
    bend = check_positions('bend', binding.render_positions(bent), expected, pairs, BEND_TOL_M)
    motion = [math.dist(a, b) for a, b in zip(binding.rest_m, bent)]
    waist = max(binding.waist, key=motion.__getitem__)
    hem = min(binding.hem, key=motion.__getitem__)
    require(motion[waist] == 0, f'waist particle {waist} moved {motion[waist]} m')
    require(motion[hem] > .02, f'hem particle {hem} moved only {motion[hem]} m')
    bend.update(max_waist_m=motion[waist], waist_particle=waist,
                min_hem_m=motion[hem], hem_particle=hem)
    return dict(seam_pairs=len(pairs), rest_area=areas, rest=rest, bend=bend)


def probe(output):
    report = dict(experiment='C1', status='FAIL', backend='offline CPU f64', ticks=0,
                  command=sys.orig_argv, revision=p0.revision(), python=sys.version.split()[0],
                  probe_sha256={}, asset=p0.BODY, node=SKIRT,
                  criteria=dict(rest_and_seams='exact', triangle_corners_and_area='exact',
                                bend='x += max(0, 1.39-y)^2 (metres)', tolerance_m=BEND_TOL_M,
                                max_waist_m=0, min_hem_over_m=.02))
    try:
        for name in ('physics_assets.py', 'verify_physics.py', 'verify_skirt.py'):
            report['probe_sha256'][name] = sha256((p0.TOOLS / name).read_bytes()).hexdigest()
        blob = (p0.ASSETS / p0.BODY).read_bytes()
        digest = report['asset_sha256'] = sha256(blob).hexdigest()
        require(digest == p0.EXPECTED[p0.BODY],
                f'SHA-256 expected {p0.EXPECTED[p0.BODY]}, got {digest}')
        body = geo.inspect_body(blob)
        for field, actual, target in p0.baseline(p0.BODY, body):
            require(actual == target, f'{field}: expected {target}, got {actual}')
        report['topology'] = body[SKIRT]
        mesh = read_skirt(blob)
        binding = build_map(mesh)
        sizes = [len(binding.waist), len(binding.hem)]
        require(sizes == [42, 62], f'expected waist/hem [42, 62], got {sizes}')
        report['metrics'] = verify(mesh, binding)
        payload = json.dumps(asdict(binding), allow_nan=False, sort_keys=True).encode()
        (output / 'map.json').write_bytes(payload)
        report.update(status='PASS', map_sha256=sha256(payload).hexdigest())
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        report['error'] = str(exc)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new run directory')
    output = parser.parse_args().output
    try:
        output.mkdir(parents=True, exist_ok=False)
        report = probe(output)
        text = f"C1 {report['status']} (offline skirt binding only)\n"
        if 'error' in report:
            text += report['error'] + '\n'
        else:
            raw, candidate = (report['topology'][k] for k in ('raw', 'candidate'))
            rings = [r['vertices'] for r in candidate['boundaries']]
            text += (f"{raw['vertices']} render vertices -> {candidate['vertices']} particles; "
                     f"{raw['triangles']} triangles; waist/hem {rings}\n")
            text += json.dumps(report['metrics'], indent=2) + '\n'
        payload = json.dumps(report, indent=2, allow_nan=False, sort_keys=True)
        (output / 'report.json').write_text(payload + '\n', encoding='utf-8')
        (output / 'summary.txt').write_text(text, encoding='utf-8')
    except OSError as exc:
        parser.error(str(exc))
    print(text, end='')
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
