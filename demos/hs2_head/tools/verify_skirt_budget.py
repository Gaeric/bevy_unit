"""R1: retest C2f with a smooth turn, then screen cheaper GS schedules, not GPU times."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import skirt_geometry as geo
from physics_assets import require
import verify_physics as p0
import verify_skirt as c1
from verify_skirt_body import YAW, check_layers, top_surface, verify_clear
import verify_skirt_gpu as gpu
from verify_skirt_replay import digest
from verify_skirt_settle import DRAG, WARMUP, motion


# Substeps per displayed frame, internal sweeps. Always sample each substep.
BASE = (24, 4)
CANDIDATES = [(24, 3), (24, 2), (12, 4), (24, 1)]
# Screen only. ~1.18 mm per pixel at C2d focus distance, not a perceptual guarantee.
LIMITS = dict(hem_rms_mm=.6, hem_p95_mm=1.2, peak_strain=.09, max_area_loss=.10,
              rest_d1_rms_mm=.05, late_d1_rms_mm=.05)


def rotations(mode):
    phase = YAW/(np.pi/3)
    yaw = np.pi/3*(3*phase**2 - 2*phase**3) if mode == 'smooth' else YAW
    return np.stack([geo.rotation(y).T for y in yaw])


def capture(binary, folder, config, mode, run, batched=False):
    n, k = config
    name = f'{mode}-{n}x{k}'
    path = folder/(name+'.f32')
    pose = ('batch-smooth' if mode == 'smooth' else 'batch') if batched else mode
    cmd = [binary, folder/'fixture.bin', path, 'gs', 'torso', '120', '3', str(n), str(k),
           '5000', str(n), pose, str(DRAG), str(WARMUP)]
    updates = 1 if batched else n
    run.update(name=name, command=list(map(str, cmd)), internal_dispatches=31*n*k)
    log = folder/(name+'.log')
    with log.open('x') as file:
        subprocess.run(cmd, check=True, timeout=180, stdout=file, stderr=subprocess.STDOUT,
                       env=dict(os.environ, RUST_LOG='warn,bevy_cloth::prepare=info', NO_COLOR='1'))
    text = log.read_text()
    for token in ('solver=ColoredGs colors=10', 'bend_colors=21', 'dynamic=42',
                  'torso_faces=30304 margin_mm=3', f'drag={DRAG} warmup={WARMUP}',
                  f'substeps={n//updates} iterations={k}', f'pose_rate={n} hold=false',
                  f'samples={(120+WARMUP)*updates} '):
        require(token in text, f'{name}: missing {token}')
    run['adapter'], = [line for line in text.splitlines() if line.startswith('adapter=')]
    run['sha256'] = digest(path)
    return np.fromfile(path, '<f4').reshape(121+WARMUP, 1113, 3).astype(float)


def assess(x, mode, binding, reference, run):
    rest = np.array(binding.rest_m)
    require(np.isfinite(x).all() and geo.norm(x[0]-rest).max() < gpu.EPS_M, 'wrong rest')
    require((rest[binding.hem, 1]-x[1, binding.hem, 1]).mean() > gpu.DROP_M, 'missing gravity')
    local = x[WARMUP:] @ rotations(mode)
    pin = float(geo.norm(local[:, binding.waist]-rest[list(binding.waist)]).max())
    require(pin < gpu.EPS_M, f'{mode}: wrong waist, {pin} m')
    hem = local[:, binding.hem]*1000
    tangent = np.cross([0., 1., 0.], hem[0])
    tangent /= geo.norm(tangent)[:, None]
    swing = ((hem-hem[0])*tangent).sum(2).mean(1)
    require(-swing[31:61].min() > 1, 'missing turn lag')
    if mode == 'sample':
        require(swing[61:67].max() > 1, 'missing abrupt rebound')
    stats = motion(local, binding.hem)
    # The original lag window only covered the first five steps of an abrupt start.
    stats.update(lag_mm=float(-swing[31:61].min()), lag_tick=int(31+swing[31:61].argmin()),
                 final_offset_mm=float(swing[-1]))
    run.update(waist_m=pin, motion=stats)
    if reference is not None:
        diff = geo.norm(hem-reference[:, binding.hem]*1000)
        stats.update(hem_rms_mm=float(np.sqrt(np.mean(diff**2))),
                     hem_p95_mm=float(np.percentile(diff, 95)), hem_max_mm=float(diff.max()))
    return local


def geometry(local, binding, torso, top, run):
    faces = np.array(binding.particle_triangles)
    edges = np.array(gpu.edges_of(binding.particle_triangles))
    rest = np.array(binding.rest_m)
    rows = run['rows'] = []
    for tick, xyz in enumerate(local):
        hits = torso.hits(xyz[faces])
        row = geo.shape(xyz, rest, faces, edges)
        row.update(tick=tick, cuts=int(hits[:, 2].sum()), other_contacts=int((hits[:, 2]==0).sum()),
                   first_pair=hits[0].tolist() if len(hits) else None)
        rows.append(row)
    check_layers(rows, local, faces, top)
    run['motion'].update(peak_strain=max(abs(r['strain']) for r in rows),
                         max_area_loss=1-min(r['area_ratio'] for r in rows))
    verify_clear(run)


def probe(args, report):
    source = args.input
    control = json.loads((source/'report.json').read_bytes())
    require(control['status'] == 'PASS' and control['experiment'] == 'C2f' and
            digest(source/'gs-turn.f32') == control['trace_sha256'], 'wrong C2f reference')
    blob = (p0.ASSETS/p0.BODY).read_bytes()
    require(digest(p0.ASSETS/p0.BODY) == p0.EXPECTED[p0.BODY], 'changed GLB')
    mesh = c1.read_skirt(blob)
    binding = c1.build_map(mesh)
    seams = c1.check_seams(mesh, binding)
    require(len(seams) == 22, 'wrong seam count')
    from verify_contact import prepare
    prepare(args.output, blob)
    (args.output/'fixture.bin').write_bytes(gpu.fixture(binding))
    torso = geo.Surface(np.fromfile(args.output/'torso.bin', '<f8').reshape(-1, 3, 3))
    top = top_surface(blob)
    report.update(binary_sha256=digest(args.binary), probe_sha256=digest(Path(__file__)),
                  body_sha256=p0.EXPECTED[p0.BODY], reference_sha256=control['trace_sha256'])
    refs = {}
    if args.reference:
        old = json.loads((args.reference/'report.json').read_bytes())
        require(old['experiment'] == 'R1' and old['status'] == 'PASS', 'bad R1 reference')
        for mode in ('sample', 'smooth'):
            name = mode+'-24x4'
            path = args.reference/(name+'.f32')
            run, = [r for r in old['runs'] if r['name'] == name]
            require(digest(path) == run['sha256'], 'changed R1 trace')
            refs[mode] = np.fromfile(path, '<f4').astype(float).reshape(-1, 1113, 3)[WARMUP:] @ rotations(mode)
        report.update(experiment='R2', max_particle_error_mm=.1)
    for config in ([BASE] if args.reference else [BASE, *CANDIDATES]):
        accepted = True
        for mode in ('sample', 'smooth'):
            run = dict(status='FAIL')
            report['runs'].append(run)
            x = capture(args.binary, args.output, config, mode, run, bool(args.reference))
            require(run['adapter'] == report['runs'][0]['adapter'], 'changed adapter')
            if not args.reference and config == BASE and mode == 'sample':
                require(run['sha256'] == control['trace_sha256'], 'C2f changed')
            if mode == 'sample':
                start = x[:WARMUP+31]
            else:
                require(np.array_equal(start, x[:WARMUP+31]), 'different pre-turn state')
            for a, b in seams:
                require(np.array_equal(x[:, binding.render_to_particle[a]],
                                       x[:, binding.render_to_particle[b]]), 'split seam')
            local = assess(x, mode, binding, refs.get(mode), run)
            geometry(local, binding, torso, top, run)
            if args.reference:
                run['max_error_mm'] = float(geo.norm(local-refs[mode]).max()*1000)
                require(run['max_error_mm'] <= report['max_particle_error_mm'], 'batch divergence')
            elif config == BASE:
                refs[mode] = local
            stats = run['motion']
            over = [key for key, limit in LIMITS.items() if key in stats and stats[key] > limit]
            require(config != BASE or not over, f'reference failed {over}')
            run.update(status='PASS' if not over else 'REJECTED', exceeded=over)
            accepted &= not over
            print(run['name'], run['status'], over, stats, flush=True)
        if accepted:
            report['survivors'].append(config)
    report['status'] = 'PASS'


def compare_view(binary, source, folder, trace, report):
    """Recheck the accepted abrupt-turn camera; smooth traces need a matching body pose."""
    import verify_skirt_view as view
    from verify_turn import image, delta, pixels

    folder.mkdir()
    report.update(binary_sha256=digest(binary), trace_sha256=digest(trace))
    view.capture(binary.resolve(), folder, trace.resolve(), WARMUP)
    view.inspect(folder, report, WARMUP)
    view.check_mesh(folder, trace, report, WARMUP)
    for tick, row in enumerate(report['frames']):
        require(image(folder, 'rigid', tick).tobytes() == image(source, 'rigid', tick).tobytes(),
                f'tick {tick}: camera or control changed')
        row['diff_accepted'] = pixels(delta(image(folder, 'moving', tick),
                                             image(source, 'moving', tick)), 8)
    for phase, start in [('rest', 0), ('late', 90)]:
        def changes(path):
            frames = [image(path, 'moving', t) for t in range(start, start+31)]
            return sum(pixels(delta(a, b), 8) for a, b in zip(frames, frames[1:]))/30
        report[phase] = [changes(source), changes(folder)]
    report.update(status='PASS', max_diff=max(r['diff_accepted'] for r in report['frames']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='R2: compare rigid batches with this R1 run')
    parser.add_argument('--view-binary', type=Path, help='also render the cheapest survivor against C2f')
    for opt in ('binary', 'input', 'output'):
        parser.add_argument('--'+opt, required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='R1', status='FAIL', command=sys.orig_argv, revision=p0.revision(),
                  limits=LIMITS, runs=[], survivors=[], performance='unverified')
    try:
        probe(args, report)
        if args.view_binary:
            report['status'] = 'FAIL'
            n, k = min(report['survivors'], key=lambda pair: pair[0]*pair[1])
            report['image'] = {}
            compare_view(args.view_binary, args.input, args.output/'view',
                         args.output/f'sample-{n}x{k}.f32', report['image'])
            report['status'] = 'PASS'
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (KeyError, IndexError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        report.update(error=str(exc))
    summary = {**report, 'runs': [{k: v for k, v in r.items() if k not in ('command', 'rows')}
                                  for r in report['runs']]}
    (args.output/'summary.txt').write_text(json.dumps(summary, indent=2)+'\n')
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report.get('error', report['survivors']))
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
