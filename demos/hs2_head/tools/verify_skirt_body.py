"""C2c: isolate first crossing, then replace synthetic spheres by the entire torso."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_assets import TOP, accessor, glb, require, transform
import skirt_geometry as geo
import verify_contact
import verify_physics as p0
import verify_skirt as c1
import verify_skirt_gpu as gpu
from verify_skirt_replay import check_motion, diagnose, digest, summary


YAW = np.pi/3 * np.clip((np.arange(121)-30)/30, 0, 1)


def control(source, baseline, name, binding, surface):
    faces = np.array(binding.particle_triangles)
    samples = []
    for mode in ('turn', 'contact'):
        stem = name+'-'+mode
        path = source/(stem+'.f32')
        require(digest(path) == baseline['runs'][stem]['sha256'], f'changed {stem}')
        samples.append(np.fromfile(path, '<f4').astype(float).reshape(121, 1113, 3))
    off, on = samples
    require(np.array_equal(off[:4], on[:4]), 'early response: recheck first crossing')
    hits = [surface.hits(x[faces]) for x in on[:4]]
    require(list(map(len, hits[:3])) == [0, 0, 0] and len(hits[3]), 'missing first crossing')
    pairs = hits[3]
    ids = np.unique(faces[pairs[:, 0]])
    require(not set(ids).intersection(binding.waist), 'crossing involves pins')
    gaps = {key: float(geo.norm(on[3, ids]-center).min()-r)
            for key, (*center, r) in gpu.PROXIES.items()}
    require(min(gaps.values()) > baseline['settings']['margin_m'], 'inside sphere margin')
    i, j, _ = pairs[0]
    return dict(first_pair=[int(i), int(j)], particles=faces[i].tolist(),
                xyz_m=on[3, faces[i]].tolist(), hits=list(map(len, hits)),
                min_particle_gap_m=gaps, first_response=int(np.flatnonzero((off != on).any((1, 2)))[0]),
                face2077_tick72=[geo.detail(x[72], faces[2077]) for x in samples])


def top_surface(blob):
    doc, buf = glb(blob)
    node, = [doc['nodes'][i] for i in doc['scenes'][0]['nodes'] if doc['nodes'][i].get('name') == TOP]
    prim, = doc['meshes'][node['mesh']]['primitives']
    points = np.array([transform(node, x) for x in accessor(doc, buf, prim['attributes']['POSITION'], 'VEC3')])
    faces = np.array(accessor(doc, buf, prim['indices'], 'SCALAR')).reshape(-1, 3)
    require(len(faces) == 4622 and prim.get('mode', 4) == 4, 'changed top')
    return geo.Surface(points[faces])


def check_layers(rows, local, faces, top):
    for row, xyz in zip(rows, local, strict=True):
        triangles = xyz[faces]
        for key, hits in [('top', top.hits(triangles)), ('self', geo.Surface(triangles).self_hits(faces))]:
            row[key+'_hits'] = len(hits)
            row[key+'_first'] = hits[0].tolist() if len(hits) else None


def verify_clear(run):
    require(len(run['rows']) == 121 and all(r['tick'] == i for i, r in enumerate(run['rows'])),
            'missing body sample')
    for row in run['rows']:
        require(row['cuts'] == row['other_contacts'] == 0,
                f"{run['name']} torso intersection at tick {row['tick']}: {row['first_pair']}")
        for key in ('top', 'self'):
            require(row[key+'_hits'] == 0,
                    f"{run['name']} {key} intersection at tick {row['tick']}: {row[key+'_first']}")


def probe(args, report):
    out = args.output
    baseline = json.loads((args.input/'report.json').read_bytes())
    require(baseline['status'] == 'PASS' and baseline['experiment'] == 'C1b/C2a', 'bad control')
    require(baseline['proxies_xyzr_m'] == json.loads(json.dumps(gpu.PROXIES)), 'changed proxies')
    blob = (p0.ASSETS/p0.BODY).read_bytes()
    mesh = c1.read_skirt(blob)
    binding = c1.build_map(mesh)
    pairs = c1.check_seams(mesh, binding)
    fixture = gpu.fixture(binding)
    require(fixture == (args.input/'fixture.bin').read_bytes(), 'changed control fixture')
    require(digest(p0.ASSETS/p0.BODY) == baseline['binding']['asset_sha256'] == p0.EXPECTED[p0.BODY],
            'changed body')
    (out/'fixture.bin').write_bytes(fixture)
    verify_contact.prepare(out, blob)
    torso = np.fromfile(out/'torso.bin', '<f8').reshape(-1, 3, 3)
    surface = geo.Surface(torso)
    report.update(body_sha256=p0.EXPECTED[p0.BODY], torso_sha256=digest(out/'torso.bin'),
                  control_sha256=digest(args.input/'report.json'), binary_sha256=digest(args.binary),
                  settings=dict(baseline['settings'], substeps=args.substeps, sweeps=args.sweeps,
                                bend_compliance=args.bend, margin_m=args.margin/1000,
                                ticks_per_frame=args.rate, pose=args.pose))
    del report['settings']['icosphere_subdivisions']
    for name in ('gs', 'jacobi'):
        report['controls'][name] = control(args.input, baseline, name, binding, surface)
        run = dict(name=name, yaw=YAW.tolist())
        report['runs'].append(run)
        gpu.run(args.binary, out, name, 'turn', binding, pairs, run,
                torso=(args.margin, args.substeps, args.sweeps, args.bend, args.rate, args.pose))
        # Analytic sphere gaps are not a metric for this collider.
        del run['min_gap_m']
        run['points'] = np.fromfile(out/(name+'-turn.f32'), '<f4').astype(float).reshape(121, 1113, 3)
        diagnose(run, surface, binding, out)
        local = check_motion(run['points'], YAW, binding)
        check_layers(run['rows'], local, np.array(binding.particle_triangles), top_surface(blob))
        hem = local[:, binding.hem]
        run['hem_peak_local_step_m'] = float(geo.norm(np.diff(hem, axis=0)).max())
        run['hem_final_15_steps_rms_m'] = float(np.sqrt(np.mean(geo.norm(np.diff(hem[-16:], axis=0))**2)))
        run['face2077_tick72'] = geo.detail(local[72], list(binding.particle_triangles[2077]))
        run['internal_dispatches_per_tick'] = args.substeps * args.sweeps * (31 if name == 'gs' else 4)
        require(abs(abs(run['peak_strain']['strain'])-run['max_abs_strain']['value']) < 1e-10,
                'strain disagreement')
        print(summary(run), flush=True)
    for run in report['runs']:
        verify_clear(run)
        run['status'] = 'PASS'
    report['status'] = 'PASS'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--margin', type=float, default=3, help='mm')
    parser.add_argument('--substeps', type=int, default=12)
    parser.add_argument('--sweeps', type=int, default=4)
    parser.add_argument('--bend', type=float, default=5000)
    parser.add_argument('--rate', type=int, default=1, help='solver ticks per 60 Hz capture')
    parser.add_argument('--pose', choices=['sample', 'hold'], default='sample')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='C2c', status='FAIL', strain='MEASURED', revision=p0.revision(),
                  command=sys.orig_argv, runs=[], controls={},
                  criteria='C1 pins/seams/drop, P1 yaw, moving hem, zero sampled SAT hits incl touches',
                  probe_sha256={p.name: digest(p) for p in [*p0.TOOLS.glob('*skirt*.py'),
                                p0.ROOT/'bevy_cloth/examples/hs2-skirt.rs']})
    try:
        probe(args, report)
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    lines = [f"C2c discrete contact {report['status']}; strain MEASURED"]
    for run in report['runs']:
        run.pop('points', None)
        if 'min_area' in run:
            lines.append(summary(run))
    if 'error' in report:
        lines.append(report['error'])
    print(lines[-1] if 'error' in report else lines[0])
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (args.output/'summary.txt').write_text('\n'.join(lines)+'\n')
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
