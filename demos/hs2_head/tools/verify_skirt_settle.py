"""C2f: compare the rejected C2e Turn with a settled, velocity-damped GPU solve."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import av
import numpy as np

from physics_assets import require
import skirt_geometry as geo
import verify_physics as p0
import verify_skirt as c1
import verify_skirt_gpu as gpu
import verify_skirt_view as view
from verify_skirt_body import YAW, check_layers, top_surface, verify_clear
from verify_skirt_replay import digest
from verify_turn import delta, image, pixels, preview


WARMUP = 45
DRAG = 30
ROT = np.stack([geo.rotation(y).T for y in YAW])


def motion(local, hem):
    r = local[:, hem]*1000
    tangent = np.cross([0., 1., 0.], r[0])
    tangent /= geo.norm(tangent)[:, None]
    swing = ((r-r[0])*tangent).sum(2).mean(1)
    result = dict(lag_mm=float(-swing[31:36].min()), rebound_mm=float(swing[61:67].max()))
    for label, a, b in [('rest', 0, 30), ('turn', 30, 60), ('stop', 60, 90), ('late', 90, 120)]:
        for order in (1, 2):
            d = geo.norm(np.diff(r[a:b+1], order, axis=0))
            result[f'{label}_d{order}_rms_mm'] = float(np.sqrt(np.mean(d*d)))
    return result


def verify_motion(old, new):
    for phase in ('rest', 'late'):
        key = phase+'_d1_rms_mm'
        require(new[key] < old[key]*.1, f'{phase}: residual vibration')
    require(new['stop_d2_rms_mm'] < .6*old['stop_d2_rms_mm'], 'excess stop acceleration')
    require(new['lag_mm'] > 1 and new['rebound_mm'] > 1, 'lost lag or rebound')


def solve(args, report):
    folder = args.output
    source = args.input
    control = json.loads((source/'report.json').read_bytes())
    ref = source/'gs-turn.f32'
    require(control['status'] == 'PASS' and control['runs'][0]['sha256'] == digest(ref)
            and control['settings']['ticks_per_frame'] == 24, 'wrong baseline')
    blob = (p0.ASSETS/p0.BODY).read_bytes()
    binding = c1.build_map(c1.read_skirt(blob))
    require(digest(p0.ASSETS/p0.BODY) == control['body_sha256'] == p0.EXPECTED[p0.BODY]
            and digest(source/'torso.bin') == control['torso_sha256'], 'changed body')
    (folder/'torso.bin').write_bytes((source/'torso.bin').read_bytes())
    (folder/'fixture.bin').write_bytes(gpu.fixture(binding))
    trace = folder/'gs-turn.f32'
    cmd = [args.solver, folder/'fixture.bin', trace, 'gs', 'torso', '120', '3', '24', '4',
           '5000', '24', 'sample', str(DRAG), str(WARMUP)]
    report['solve'] = list(map(str, cmd))
    with (folder/'solve.log').open('x') as log:
        subprocess.run(cmd, check=True, timeout=240, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, RUST_LOG='warn,bevy_cloth::prepare=info', NO_COLOR='1'))
    text = (folder/'solve.log').read_text()
    for item in ('solver=ColoredGs', 'substeps=1 iterations=4', 'pose_rate=24 hold=false',
                 'torso_faces=30304 margin_mm=3', f'drag={DRAG} warmup={WARMUP}',
                 f'samples={(120+WARMUP)*24} '):
        require(item in text, 'missing '+item)
    x = np.fromfile(trace, '<f4').reshape(121+WARMUP, 1113, 3).astype(float)
    rest = np.array(binding.rest_m)
    require(np.isfinite(x).all() and geo.norm(x[0]-rest).max() <= gpu.EPS_M, 'invalid rest')
    require((rest[binding.hem, 1]-x[1, binding.hem, 1]).mean() > gpu.DROP_M, 'missing gravity')
    local = x[WARMUP:] @ ROT
    pin = float(geo.norm(local[:, binding.waist]-rest[list(binding.waist)]).max())
    require(pin < gpu.EPS_M, 'moving waist')
    before = np.fromfile(ref, '<f4').reshape(121, 1113, 3).astype(float) @ ROT
    report.update(before=motion(before, binding.hem), after=motion(local, binding.hem),
                  waist_m=pin, trace_sha256=digest(trace), baseline_sha256=digest(ref))
    verify_motion(report['before'], report['after'])
    faces = np.array(binding.particle_triangles)
    edges = np.array(gpu.edges_of(binding.particle_triangles))
    body = geo.Surface(np.fromfile(folder/'torso.bin', '<f8').reshape(-1, 3, 3))
    rows = report['rows'] = []
    for tick, points in enumerate(local):
        hits = body.hits(points[faces])
        row = geo.shape(points, rest, faces, edges)
        row.update(tick=tick, cuts=int(hits[:, 2].sum()), other_contacts=int((hits[:, 2]==0).sum()),
                   first_pair=hits[0].tolist() if len(hits) else None)
        rows.append(row)
    check_layers(rows, local, faces, top_surface(blob))
    verify_clear(dict(name='settled', rows=rows))
    report.update(peak_strain=max(abs(r['strain']) for r in rows),
                  min_area=min(r['area_ratio'] for r in rows))
    print(report['after'], flush=True)
    return trace


def compare(args, trace, report):
    folder, previous = args.output, args.previous
    old = json.loads((previous/'report.json').read_bytes())
    require(old['status'] == 'PASS' and old['sha256']['gs-turn.f32'] == report['baseline_sha256'],
            'wrong previous capture')
    view.capture(args.binary.resolve(), folder, trace, WARMUP)
    view.inspect(folder, report, WARMUP)
    view.check_mesh(folder, trace, report, WARMUP)
    require(report['adapter'] == old['adapter'], 'changed adapter')
    for tick in range(121):
        require(image(folder, 'rigid', tick).tobytes() == image(previous, 'rigid', tick).tobytes(),
                f'changed camera or rigid control {tick}')
    for phase, start in [('rest', 0), ('late', 90)]:
        def changes(path):
            frames = [image(path, 'moving', t) for t in range(start, start+31)]
            return sum(pixels(delta(a, b), 8) for a, b in zip(frames, frames[1:]))/30
        a, b = changes(previous), changes(folder)
        report[phase+'_changed_pixels_per_frame'] = [a, b]
        require(b < a*.2, f'{phase}: visible jitter remains')
    video = folder/'skirt.mp4'
    preview(folder, video, ('PREVIOUS', 'SETTLED   /   DAMPED'), previous=previous)
    with av.open(str(video)) as stream:
        times = [f.pts*f.time_base for f in stream.decode(video=0)]
        require(len(times) == 484 and all(t*60 == i for i, t in enumerate(times)), 'wrong timestamps')
    report.update(decoded=len(times), video_sha256=digest(video))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('solver', 'binary', 'input', 'previous', 'output'):
        parser.add_argument('--'+opt, required=True, type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='C2f', status='FAIL', revision=p0.revision(), command=sys.orig_argv,
                  warmup=WARMUP, drag_per_s=DRAG)
    try:
        report['sha256'] = {f.name: digest(f) for f in [args.solver, args.binary, Path(__file__)]}
        trace = solve(args, report)
        compare(args, trace, report)
        report['status'] = 'PASS'
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (KeyError, IndexError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        report.update(error=str(exc))
    summary = json.dumps({k: v for k, v in report.items() if k not in ('frames', 'rows')}, indent=2)
    (args.output/'summary.txt').write_text(summary+'\n')
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(summary)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
