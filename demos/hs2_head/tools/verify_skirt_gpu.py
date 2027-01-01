"""C1b/C2a: capture production XPBD skirts, then check the exported frames offline."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

from physics_assets import require
import verify_physics as p0
import verify_skirt as c1


TICKS = {'zero': 8, 'still': 600, 'turn': 120, 'contact': 120}
# Synthetic spheres inside the skirt, in model metres. Not fitted body surfaces.
PROXIES = {'pelvis': (0, 1.31, -.012, .094),
           'thigh_xp': (.072, 1.125, -.04, .077),
           'thigh_xn': (-.072, 1.125, -.04, .077)}
# ~8 FP32 ulps at waist height. First drop floor is <1% of free fall at 60 Hz.
EPS_M = 1e-6
DROP_M = 1e-5


def fixture(binding):
    data = bytearray(b'HS2SKIN1')
    for fmt, rows in [('<3f', binding.rest_m), ('<3I', binding.particle_triangles),
                      ('<42I', [binding.waist]), ('<4f', PROXIES.values())]:
        for row in rows:
            data.extend(struct.pack(fmt, *row))
    return data


def frames(path, ticks, count=1113):
    """Yield XYZ triples in map.json particle order (world metres), tick 0 included."""
    stride = count * 12
    require(path.stat().st_size == (ticks + 1) * stride, f'{path}: wrong frame count or size')
    with path.open('rb') as f:
        for tick in range(ticks + 1):
            data = f.read(stride)
            require(len(data) == stride, f'{path}: short tick {tick}')
            yield tuple(struct.iter_unpack('<3f', data))


def edges_of(faces):
    return sorted({(min(a, b), max(a, b)) for face in faces
                   for a, b in zip(face, face[1:] + face[:1])})


def relative_changes(label, actual, rest, ids):
    changes = []
    for i, (length, ref) in enumerate(zip(actual, rest, strict=True)):
        change = length / ref - 1
        if not (length > 0 and math.isfinite(change)):
            raise ValueError(f'{label} {ids[i]}: invalid {length} vs {ref}')
        changes.append(abs(change))
    peak = max(changes)
    return peak, ids[changes.index(peak)], sum(changes) / len(changes)


def measure(path, motion, binding, pairs):
    rest = binding.rest_m
    faces = binding.particle_triangles
    edges = edges_of(faces)
    lengths = [math.dist(rest[a], rest[b]) for a, b in edges]
    areas = [c1.area_m2(rest[a], rest[b], rest[c]) for a, b, c in faces]
    moving = motion in ('turn', 'contact')
    previous = rest
    previous_xyz = None
    for tick, xyz in enumerate(frames(path, TICKS[motion], len(rest))):
        label = f'{path.name} tick {tick}'
        if tick > 1 and motion != 'zero':
            require(xyz != previous_xyz, f'{label} frozen GPU mesh')
        previous_xyz = xyz
        for i, p in enumerate(xyz):
            if not all(map(math.isfinite, p)):
                raise ValueError(f'{label} particle {i}: nonfinite {p}')
        render = binding.render_positions(xyz)
        for a, b in pairs:
            require(render[a] == render[b], f'{label} seam gap {a}/{b}')
        # Invert P1 at the tick endpoint in f64, independent of Bevy transforms.
        yaw = math.pi / 3 * min(1, max(0, (tick-30)/30)) if moving else 0
        s, c = math.sin(yaw), math.cos(yaw)
        local = [(c*x-s*z, y, s*x+c*z) for x, y, z in xyz]
        drift = [math.dist(a, b) for a, b in zip(local, rest)]
        pin = max(binding.waist, key=drift.__getitem__)
        require(drift[pin] <= EPS_M,
                f'{label} waist {pin}: expected {rest[pin]}, got {local[pin]} m')
        if tick == 0 or motion == 'zero':
            i = drift.index(max(drift))
            require(drift[i] <= EPS_M, f'{label} rest drift {i}: {drift[i]} m')
        hem = binding.hem
        drop = sum(rest[i][1] - xyz[i][1] for i in hem) / len(hem)
        if tick == 1 and motion != 'zero':
            require(drop > DROP_M, f'{label} missing hem drop: {drop} m')
        strain, edge, mean = relative_changes(
            f'{label} edge', (math.dist(xyz[a], xyz[b]) for a, b in edges), lengths, edges)
        area, face, _ = relative_changes(
            f'{label} face', (c1.area_m2(xyz[a], xyz[b], xyz[c]) for a, b, c in faces),
            areas, range(len(faces)))
        row = dict(tick=tick, yaw_rad=yaw, pin_m=drift[pin], pin=pin, drift_m=max(drift),
                   hem_drop_m=drop, hem_relative_m=max(drift[i] for i in hem),
                   hem_step_m=max(math.dist(local[i], previous[i]) for i in hem),
                   max_abs_strain=strain, edge=edge, mean_abs_strain=mean,
                   max_abs_area_change=area, face=face,
                   worst_face_area_ratio=c1.area_m2(*(xyz[i] for i in faces[face])) / areas[face])
        if moving:
            for name, (x, y, z, r) in PROXIES.items():
                gap, i = min((math.dist(p, (x, y, z)) - r, i) for i, p in enumerate(local))
                row[name + '_gap_m'] = gap
                row[name + '_particle'] = i
        yield row
        previous = local


def metrics(rows, motion):
    def worst(key, index=None, select=max):
        row = select(rows, key=lambda r: r[key])
        result = dict(tick=row['tick'], value=row[key])
        if index:
            result[index] = row[index]
        return result

    result = dict(ticks=len(rows)-1, seam_gap_m=0, waist_m=worst('pin_m', 'pin'),
                  drift_m=worst('drift_m'), first_drop_m=rows[1]['hem_drop_m'],
                  peak_drop_m=worst('hem_drop_m'), final_drop_m=rows[-1]['hem_drop_m'],
                  max_abs_strain=worst('max_abs_strain', 'edge'),
                  max_abs_area_change=worst('max_abs_area_change', 'face'),
                  final_mean_abs_strain=rows[-1]['mean_abs_strain'])
    if motion != 'zero':
        result['last_second_max_hem_step_m'] = max(r['hem_step_m'] for r in rows[-60:])
    if motion in ('turn', 'contact'):
        require(max(r['hem_step_m'] for r in rows[31:61]) > DROP_M,
                'hem frozen relative to moving waist')
        result['min_gap_m'] = {name: worst(name+'_gap_m', name+'_particle', min)
                               for name in PROXIES}
    return result


def check_response(off, on):
    # Compare against analytic enclosing spheres (the actual colliders are inscribed).
    for name in PROXIES:
        a, b = off['min_gap_m'][name], on['min_gap_m'][name]
        require(a['value'] < -EPS_M, f'{name}: no penetration in off control: {a}')
        require(b['value'] >= 0, f'{name}: contact missing or residual penetration: {b}')


def run(binary, output, solver, motion, binding, pairs, result, *, torso=None):
    stem = f'{solver}-{motion}'
    path = output / (stem + '.f32')
    ticks = TICKS[motion]
    cmd = [str(binary), str(output / 'fixture.bin'), str(path), solver, motion, str(ticks)]
    substeps, sweeps = 12, 4
    if torso is not None:
        require(motion == 'turn', 'torso requires P1 Turn')
        margin, total, sweeps, bend, rate, mode = torso
        require(1 <= rate <= 24 and total % rate == 0, 'invalid pose rate')
        substeps = total // rate
        cmd[4] = 'torso'
        cmd.extend(map(str, torso))
    result.update(command=cmd, status='FAIL')
    with (output / (stem + '.log')).open('w') as log:
        proc = subprocess.run(cmd, timeout=180, stdout=log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, RUST_LOG='warn,bevy_cloth::prepare=info',
                                       NO_COLOR='1'))
    require(proc.returncode == 0, f'{stem}: GPU probe exited {proc.returncode}; see {stem}.log')
    lines = (output / (stem + '.log')).read_text().splitlines()
    for key, token in [('adapter', 'adapter='), ('prepared', 'cloth prepared'),
                       ('clock', f'ticks={ticks} '), ('timing', ('samples=', 'timing='))]:
        matches = [s for s in lines if ('cloth prepared' in s if key == 'prepared'
                                        else s.startswith(token))]
        require(len(matches) == 1, f'{stem}: missing or ambiguous {key}')
        result[key] = matches[0]
    expected = 'ColoredGs' if solver == 'gs' else 'Jacobi'
    pins = 'fixed=0 dynamic=42' if motion in ('turn', 'contact') else 'fixed=42 dynamic=0'
    if torso is not None:
        require(f'torso_faces=30304 margin_mm={margin:g}' in lines, 'missing body collider')
        require(f'pose_rate={rate} hold={str(mode == "hold").lower()}' in lines, 'wrong pose rate')
        if result['timing'].startswith('samples='):
            require(result['timing'].startswith(f'samples={ticks*rate} '), 'incomplete solver ticks')
    for item in (f'solver={expected}', pins, 'particles=1113',
                 f'substeps={substeps} iterations={sweeps}'):
        require(item in result['prepared'], f'{stem}: expected {item} in preparation log')
    result['sha256'] = sha256(path.read_bytes()).hexdigest()
    rows = list(measure(path, motion, binding, pairs))
    with (output / (stem + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result.update(metrics(rows, motion))


def probe(binary, output):
    report = dict(experiment='C1b/C2a', status='FAIL', command=sys.orig_argv,
                  revision=p0.revision(), python=sys.version.split()[0], runs={},
                  format='v1: headerless <f4[ticks+1,1113,3], XYZ world metres at 60 Hz',
                  proxies_xyzr_m=PROXIES, criteria=dict(pin_and_rest_m=EPS_M,
                  seam_m=0, first_drop_over_m=DROP_M, moving_hem_step_over_m=DROP_M,
                  lengths_and_areas='finite positive', contact='off < -epsilon, on >= 0 m'),
                  settings=dict(substeps=12, sweeps=4, mean_mass_kg=.00007,
                  stretch_compliance=.001, bend_compliance=5000, gravity_m_s2=9.81,
                  margin_m=.003, icosphere_subdivisions=3))
    try:
        source = report['binding'] = c1.probe(output)
        require(source['status'] == 'PASS', source.get('error', 'C1a failed'))
        report['binary_sha256'] = sha256(binary.read_bytes()).hexdigest()
        report['probe_sha256'] = {str(p.relative_to(p0.ROOT)): sha256(p.read_bytes()).hexdigest()
                                  for p in (Path(__file__).resolve(),
                                            p0.ROOT/'bevy_cloth/examples/hs2-skirt.rs')}
        binding = c1.SkirtMap(**json.loads((output/'map.json').read_bytes()))
        mesh = c1.read_skirt((p0.ASSETS/p0.BODY).read_bytes())
        pairs = c1.check_seams(mesh, binding)
        edges = edges_of(binding.particle_triangles)
        degree = Counter(i for pair in edges for i in pair)
        report.update(edges=len(edges), max_degree=degree.most_common(1)[0],
                      degree_histogram=dict(Counter(degree.values())))
        (output/'fixture.bin').write_bytes(fixture(binding))
        for solver in ('gs', 'jacobi'):
            for motion in TICKS:
                stem = f'{solver}-{motion}'
                result = report['runs'][stem] = {}
                run(binary, output, solver, motion, binding, pairs, result)
                if motion == 'contact':
                    check_response(report['runs'][solver+'-turn'], result)
                result['status'] = 'PASS'
                print(stem, result['max_abs_strain'], flush=True)
        report['status'] = 'PASS'
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
        report['error'] = str(exc)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path, help='built hs2-skirt example')
    parser.add_argument('--output', required=True, type=Path, help='new run directory')
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        report = probe(args.binary.resolve(), args.output)
        text = f"C1b/C2a {report['status']} (GPU readback, not visual or performance acceptance)\n"
        for name, r in report['runs'].items():
            if r.get('status') == 'PASS':
                text += (f"{name}: {r['ticks']} ticks, first/last mean drop "
                         f"{1000*r['first_drop_m']:.3f}/{1000*r['final_drop_m']:.3f} mm, "
                         f"peak |strain| {r['max_abs_strain']['value']:.3%}\n")
        if 'error' in report:
            text += report['error'] + '\n'
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        (args.output/'report.json').write_text(payload + '\n', encoding='utf-8')
        (args.output/'summary.txt').write_text(text, encoding='utf-8')
    except OSError as exc:
        parser.error(str(exc))
    print(text, end='')
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
