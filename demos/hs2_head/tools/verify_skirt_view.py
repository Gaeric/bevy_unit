"""C2d: actual HS2 materials, identical ponytail playback, rigid vs GPU trace skirt."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import av
import numpy as np

import skirt_geometry as geo
import verify_skirt as c1
from verify_skirt_body import YAW, top_surface
from physics_assets import require
import verify_physics as p0
from verify_skirt_replay import digest
from verify_turn import CHECK, LAST, SIZE, delta, image, pixels, preview


def capture(binary, folder, trace, warmup=0, combined=False):
    camera = 'motion' if combined else 'skirt'
    for name in ('moving', 'rigid', 'frozen'):
        single = name == 'frozen'
        dest = folder / ('frozen.png' if single else name)
        cmd = [binary, '--view', camera, '--width', str(SIZE[0]), '--height', str(SIZE[1]),
               '--samples', '1', '--output', dest, '--turn-tick', str(CHECK if single else 0)]
        if not single:
            cmd.extend(['--turn-end', str(LAST)])
        if name != 'rigid':
            cmd.extend(['--skirt-trace', trace, '--skirt-warmup', str(warmup)])
        elif combined:
            cmd.append('--rigid-tail')
        if name == 'moving':
            cmd.extend(['--skirt-dump', folder/'render.bin'])
        print('Capturing', name, flush=True)
        with (folder/f'{name}.log').open('x') as log:
            subprocess.run(cmd, check=True, cwd=p0.ROOT, timeout=420, stdout=log,
                           stderr=subprocess.STDOUT, env=dict(os.environ, NO_COLOR='1',
                           RUST_LOG='warn,hs2_head=info,bevy_render::renderer=info'))


def check_mesh(folder, trace, report, warmup=0):
    path = folder/'render.bin'
    dtype = np.dtype([('tick', '<u4'), ('xyz', '<f4', (1135, 3))])
    require(path.stat().st_size == 121*dtype.itemsize, 'wrong render sample count')
    samples = np.fromfile(path, dtype)
    require(np.array_equal(samples['tick'], np.arange(121)), 'wrong render ticks')
    blob = (p0.ASSETS/p0.BODY).read_bytes()
    mesh = c1.read_skirt(blob)
    binding = c1.build_map(mesh)
    xyz = samples['xyz'].astype(float)
    for a, b in c1.check_seams(mesh, binding):
        require(np.array_equal(xyz[:, a], xyz[:, b]), f'open seam {a}/{b}')
    reference = np.fromfile(trace, '<f4').astype(float).reshape(121+warmup, 1113, 3)[warmup:]
    error = float(geo.norm(xyz-reference[:, binding.render_to_particle]).max())
    require(error <= 1e-6, f'wrong world mesh: {error} m')
    torso = geo.Surface(np.fromfile(trace.parent/'torso.bin', '<f8').reshape(-1, 3, 3))
    top = top_surface(blob)
    faces = np.array(binding.particle_triangles)
    for tick, (frame, yaw) in enumerate(zip(xyz, YAW, strict=True)):
        tri = (frame @ geo.rotation(yaw).T)[np.array(mesh.triangles)]
        require(not len(torso.hits(tri)), f'render torso intersection at {tick}')
        require(not len(top.hits(tri)), f'render top intersection at {tick}')
        require(not len(geo.Surface(tri).self_hits(faces)), f'render self intersection at {tick}')
    report.update(render_sha256=digest(path), max_world_error_m=error, render_frames=len(samples))


def inspect(folder, report, warmup=0, combined=False):
    adapters = set()
    for name, ticks in [('moving', range(1, LAST+1)), ('rigid', []), ('frozen', [CHECK])]:
        log = (folder/f'{name}.log').read_text()
        adapter = re.search(r'AdapterInfo \{ (.+?) \}', log)
        rigid_tail = str(combined and name == 'rigid').lower()
        require(adapter and f'rigid_tail={rigid_tail}, hair_shadow=true' in log, f'{name}: wrong setup')
        adapters.add(adapter[1])
        count = 1 if name == 'frozen' else LAST+1
        require(log.count('Readback ') == log.count('Saved ') == count and
                log.count(' bake complete (v0)') == 5, f'{name}: incomplete capture')
        require(log.count('Skirt bound: 1113 particles, 121 frames') == int(name != 'rigid'),
                f'{name}: missing or unexpected trace')
        require(list(map(int, re.findall(r'Skirt tick (\d+)', log))) == list(ticks),
                f'{name}: wrong skirt playback')
        if count > 1:
            require(list(map(int, re.findall(r'Requesting turn tick (\d+)', log))) == list(range(count)),
                    f'{name}: missed tick')
    require(len(adapters) == 1, 'changed adapter')
    report['adapter'] = adapters.pop()
    rows = report['frames'] = []
    for tick in range(LAST+1):
        rigid, moving = (image(folder, name, tick) for name in ('rigid', 'moving'))
        diff = delta(rigid, moving)
        if tick == 0 and not warmup:
            require(rigid.tobytes() == moving.tobytes(), 'changed rest image')
        if tick == CHECK:
            require(moving.tobytes() == image(folder, 'frozen').tobytes(), 'seek mismatch')
        if 61 <= tick <= 72:
            require(pixels(delta(previous, moving), 8) > 0, f'frozen skirt at {tick}')
        previous = moving
        rows.append(dict(tick=tick, changed_pixels=pixels(diff, 8)))
        if combined:
            rows[-1].update(upper=pixels(diff.crop((0, 0, SIZE[0], 200)), 8),
                            lower=pixels(diff.crop((0, 280, *SIZE)), 8))
    if combined:
        for region in ('upper', 'lower'):
            require(max(r[region] for r in rows[61:73]) >= 50, f'no {region} response')
    for phase, lo, hi in [('turn', 31, 60), ('stop', 61, 90)]:
        peak = max(rows[lo:hi+1], key=lambda r: r['changed_pixels'])
        require(peak['changed_pixels'] >= 100, f'no {phase} response')
        report[phase] = peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--combined', action='store_true', help='C2f skirt and ponytail vs rigid')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='C2d', status='FAIL', command=sys.orig_argv, revision=p0.revision())
    try:
        trace = (args.input/'gs-turn.f32').resolve()
        source = json.loads((args.input/'report.json').read_bytes())
        warmup = 0
        if args.combined:
            report['experiment'] = 'H2+C2f'
            require(source['experiment'] == 'C2f' and source['status'] == 'PASS'
                    and digest(trace) == source['trace_sha256']
                    and digest(p0.ASSETS/p0.BODY) == p0.EXPECTED[p0.BODY], 'invalid C2f source')
            warmup = source['warmup']
        else:
            gs, = [r for r in source['runs'] if r['name'] == 'gs']
            require(source['experiment'] == 'C2c' and source['status'] == gs['status'] == 'PASS'
                    and digest(trace) == gs['sha256'] and digest(p0.ASSETS/p0.BODY) == source['body_sha256'],
                    'invalid C2c source')
        report['sha256'] = {p.name: digest(p) for p in (args.binary, trace, args.input/'report.json',
                            p0.ASSETS/p0.HAIR, Path(__file__), p0.TOOLS/'verify_turn.py')}
        capture(args.binary.resolve(), out, trace, warmup, args.combined)
        inspect(out, report, warmup, args.combined)
        if not args.combined:
            require(digest(trace.parent/'torso.bin') == source['torso_sha256'], 'changed torso')
        check_mesh(out, trace, report, warmup)
        if args.combined:
            require(report['render_sha256'] == source['render_sha256'], 'changed C2f skirt')
            video = out/'motion.mp4'
            preview(out, video, ('RIGID', 'PONYTAIL   +   SKIRT'))
        else:
            video = out/'skirt.mp4'
            preview(out, video, ('RIGID SKIRT', 'XPBD GS   /   TORSO'), 'GRAVITY')
        with av.open(str(video)) as stream:
            times = [f.pts*f.time_base for f in stream.decode(video=0)]
            require(len(times) == 4*(LAST+1) and all(t*60 == i for i, t in enumerate(times)),
                    'bad video timestamps')
        report.update(status='PASS', decoded=len(times), video_sha256=digest(video))
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report.update(error=str(exc))
    text = json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'summary.txt').write_text(text+'\n')
    print(text)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
