"""C2b: replay C1b contact traces and measure their actual torso crossings."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import av
import numpy as np
import PIL

from physics_assets import require
import skirt_geometry as geo
from skirt_movie import movie
import verify_contact
import verify_physics as p0
import verify_skirt as c1
import verify_skirt_gpu as gpu


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_motion(points, yaw, binding):
    expected = np.pi/3 * np.clip((np.arange(121)-30)/30, 0, 1)
    require(len(yaw) == 121 and np.allclose(yaw, expected, rtol=0, atol=1e-12), 'wrong P1 yaw')
    require(points.shape == (121, len(binding.rest_m), 3) and np.isfinite(points).all(),
            'missing or nonfinite samples')
    local = points @ np.stack([geo.rotation(y).T for y in yaw])
    drift = geo.norm(local - binding.rest_m)
    require(drift[0].max() <= gpu.EPS_M and drift[:, binding.waist].max() <= gpu.EPS_M,
            'wrong rest or waist pose')
    step = geo.norm(np.diff(local[:, binding.hem], axis=0)).max(axis=1)
    require(step[30:60].max() > gpu.DROP_M and np.all(step > 0), 'frozen hem')
    return local


def diagnose(run, surface, binding, output):
    name, points = run['name'], run['points']
    local = check_motion(points, run['yaw'], binding)
    faces, rest = np.array(binding.particle_triangles), np.array(binding.rest_m)
    edges = np.array(gpu.edges_of(binding.particle_triangles))
    rows = run['rows'] = []
    longest = streak = entries = 0
    with (output/f'{name}-pairs.csv').open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['tick', 'skirt_face', 'torso_face', 'transverse'])
        for tick, xyz in enumerate(local):
            pairs = surface.hits(xyz[faces])
            writer.writerows((tick, *pair) for pair in pairs.tolist())
            cuts = pairs[pairs[:, 2] == 1, :2]
            row = geo.shape(points[tick], rest, faces, edges)
            row.update(tick=tick, cuts=len(cuts), other_contacts=len(pairs)-len(cuts),
                       first_pair=cuts[0].tolist() if len(cuts) else None,
                       min_face_cuts=int((cuts[:, 0] == row['face']).sum()))
            rows.append(row)
            if len(cuts) and not streak:
                entries += 1
            streak = streak + 1 if len(cuts) else 0
            longest = max(longest, streak)
    touching = [r for r in rows if r['cuts']]
    run.update(first_cut=next(iter(touching), None), cut_ticks=len(touching), longest=longest,
               reentries=max(0, entries-1), peak_cut=max(rows, key=lambda r: r['cuts']),
               peak_strain=max(rows, key=lambda r: abs(r['strain'])),
               min_area=min(rows, key=lambda r: r['area_ratio']))
    worst = run['min_area']
    f, i = faces[worst['face']], worst['tick']
    run['collapse'] = dict(particles=f.tolist(), rest=geo.detail(rest, f),
                           neighborhood=[dict(tick=t, **geo.detail(points[t], f))
                                         for t in range(max(0, i-2), min(121, i+3))])


def probe(source, output, scratch, report):
    raw = json.loads((source/'report.json').read_bytes())
    require(raw['status'] == 'PASS' and raw['experiment'] == 'C1b/C2a', 'invalid capture')
    asset = p0.ASSETS/p0.BODY
    require(digest(asset) == raw['binding']['asset_sha256'] == p0.EXPECTED[p0.BODY], 'changed body')
    require(digest(source/'map.json') == raw['binding']['map_sha256'], 'changed map')
    report.update(body_sha256=digest(asset), capture_sha256=digest(source/'report.json'),
                  map_sha256=digest(source/'map.json'), capture_settings=raw['settings'])
    mapping = json.loads((source/'map.json').read_bytes())
    blob = asset.read_bytes()
    rebuilt = c1.build_map(c1.read_skirt(blob))
    require(json.loads(json.dumps(vars(rebuilt))) == mapping, 'map differs from GLB')
    binding = c1.SkirtMap(**mapping)
    verify_contact.prepare(scratch, blob)
    torso = np.fromfile(scratch/'torso.bin', '<f8').reshape(-1, 3, 3)
    surface = geo.Surface(torso)
    for name in ('gs', 'jacobi'):
        stem = name + '-contact'
        capture = raw['runs'][stem]
        path = source/(stem+'.f32')
        csv_path = source/(stem+'.csv')
        require(capture['status'] == 'PASS' and digest(path) == capture['sha256'], f'changed {stem}')
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        require([int(r['tick']) for r in rows] == list(range(121)), f'wrong ticks {stem}')
        run = dict(name=name, points=np.fromfile(path, '<f4').astype(float).reshape(-1, 1113, 3),
                   sha256=digest(path), csv_sha256=digest(csv_path), adapter=capture['adapter'],
                   yaw=[float(r['yaw_rad']) for r in rows])
        report['runs'].append(run)
        diagnose(run, surface, binding, output)
        require(abs(abs(run['peak_strain']['strain']) - capture['max_abs_strain']['value']) < 1e-10,
                f'{name}: strain disagrees with C1b')
        print(summary(run), flush=True)
    report['video'] = movie(output, scratch, torso, binding, report['runs'])
    report['video']['sha256'] = digest(output/'skirt.mp4')
    report['status'] = 'PASS'
    report['torso_clear'] = not any(r['cut_ticks'] for r in report['runs'])


def summary(run):
    peak, strain, area = (run[k] for k in ('peak_cut', 'peak_strain', 'min_area'))
    return (f"{run['name']}: cuts {run['cut_ticks']}/121, longest {run['longest']}, "
            f"peak {peak['cuts']} pairs @{peak['tick']}; edge {strain['edge']} "
            f"{strain['strain']:+.3%} @{strain['tick']}; min area face {area['face']} "
            f"{area['area_ratio']:.3%} @{area['tick']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='C2b', status='FAIL', quality='MEASURED', revision=p0.revision(),
                  command=sys.orig_argv, runs=[], backend='CPU f64 SAT / f32 raster',
                  criteria='C1b hashes, P1 pose, moving hem, strain agreement, decoded timestamps',
                  eps_m=geo.EPS_M, python=sys.version.split()[0], numpy=np.__version__,
                  av=av.__version__, pillow=PIL.__version__,
                  probe_sha256={p.name: digest(p) for p in p0.TOOLS.glob('*skirt*') if p.is_file()})
    try:
        with TemporaryDirectory() as scratch:
            probe(args.input, args.output, Path(scratch), report)
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (KeyError, ValueError, TypeError, IndexError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    for run in report['runs']:
        run.pop('points', None)
    lines = [f"C2b checks {report['status']}; quality MEASURED (no solver acceptance)"]
    lines.extend(summary(r) for r in report['runs'] if 'peak_cut' in r)
    if 'error' in report:
        lines.append(report['error'])
    (args.output/'summary.txt').write_text('\n'.join(lines)+'\n')
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(lines[-1] if 'error' in report else lines[0])
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
