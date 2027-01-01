"""R5b: exact rigid-batch and original-material A/B for single-group GS tails."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from physics_assets import require
import verify_physics as p0
import verify_skirt_budget as budget
from verify_skirt_replay import digest


def schedule(text, tail):
    selected = re.findall(r'GS sequence=(\d+) stretch_tail=(\d+) bend_tail=(\d+)', text)
    pair = ('3', '6') if tail else ('0', '0')
    require(selected == [(str(i), *pair) for i in range(1, 166)], 'missing batch or wrong GS pipelines')
    for token in ('particles=1113 stretch=3235 solver=ColoredGs colors=10 bend=3131 bend_colors=21',
                  'dynamic=42 tethers=0', 'substeps=24 iterations=4'):
        require(text.count(token) == 1, 'wrong solver: '+token)
    # Encoded schedule inferred from actual pipeline selection, not hardware counters.
    saved = sum(max(0, int(n)-1) for n in pair)
    return dict(batches=len(selected), suffix_colors=list(map(int, pair)),
                internal_dispatches_per_tick=96*(31-saved), groups_per_tick=96*(116-saved),
                storage_barriers_per_tick=96*saved)


def compare(a, b):
    require(a.shape == b.shape == (166, 1113, 3), 'wrong trace size')
    require(np.isfinite(a).all() and np.isfinite(b).all(), 'nonfinite positions')
    err = budget.geo.norm(a.astype(float)-b.astype(float))*1000
    bad = np.argwhere(a.view('<u4') != b.view('<u4'))
    if len(bad):
        i, p, axis = bad[0]
        raise ValueError(f'first difference sequence={i} particle={p} axis={axis}: '
                         f'{a[i,p,axis]} != {b[i,p,axis]}, peak={err.max()} mm')
    return dict(samples=err.size, max_mm=float(err.max()), rms_mm=float(np.sqrt(np.mean(err**2))))


def uniforms(text):
    rows = [(int(i), int(n)) for i, n in re.findall(r'Rigid uniform sequence=(\d+) bytes=(\d+)', text)]
    require([i for i, _ in rows] == list(range(166)), 'missing rigid batch upload record')
    size = rows[76][1]
    require(size >= 24*64 and size % 24 == 0, 'invalid moving batch size')
    for i, n in rows:
        expected = size if 76 <= i <= 105 else 64 if i in (0, 106) else 0
        require(n == expected, f'wrong upload sequence={i}: {n} vs {expected}')
    return dict(writes=sum(n > 0 for _, n in rows), bytes=sum(n for _, n in rows),
                old_full_writes=len(rows), old_full_bytes=size*len(rows), stride=size//24)


def execute(cmd, path, run):
    run['command'] = list(map(str, cmd))
    with path.open('x') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=420,
                       env=dict(os.environ, NO_COLOR='1', RUST_LOG='warn,hs2_head=info,bevy_cloth::prepare=info,'
                                'bevy_cloth::solver::tick=debug,bevy_cloth::solver::rigid_batch=debug,'
                                'bevy_render::renderer=info'))
    text = path.read_text()
    selected = re.findall(r'BVH sequence=(\d+) direct=(true|false)', text)
    direct = str(run.get('direct', False)).lower()
    require(selected == [(str(i), direct) for i in range(1,166)], 'wrong BVH pipeline')
    run['uniforms'] = uniforms(text)
    run['schedule'] = schedule(text, run['tail64'])
    return text


def numeric(args, report):
    ref = args.reference
    old = json.loads((ref/'report.json').read_bytes())
    require(old['experiment'] == 'R2' and old['status'] == 'PASS', 'bad R2 reference')
    blob = (p0.ASSETS/p0.BODY).read_bytes()
    binding = budget.c1.build_map(budget.c1.read_skirt(blob))
    require(budget.gpu.fixture(binding) == (ref/'fixture.bin').read_bytes(), 'changed R2 fixture')
    from verify_contact import prepare
    prepare(args.output, blob)
    require(digest(args.output/'torso.bin') == digest(ref/'torso.bin'), 'changed R2 torso')
    torso = budget.geo.Surface(np.fromfile(args.output/'torso.bin', '<f8').reshape(-1, 3, 3))
    top = budget.top_surface(blob)
    for mode, pose in [('sample', 'batch'), ('smooth', 'batch-smooth')]:
        name = mode+'-24x4'
        oracle, = [r for r in old['runs'] if r['name'] == name]
        require(digest(ref/(name+'.f32')) == oracle['sha256'], 'changed reference trace')
        for tail, solver in enumerate(('gs', 'gs-direct' if args.direct else 'gs-tail64')):
            path = args.output/(mode+'-'+solver+'.f32')
            run = dict(name=path.stem, mode=mode, tail64=solver=='gs-tail64', direct=solver=='gs-direct')
            report['runs'].append(run)
            cmd = [args.binary, ref/'fixture.bin', path, solver, 'torso', '120', '3', '24', '4',
                   '5000', '24', pose, '30', '45']
            text = execute(cmd, path.with_suffix('.log'), run)
            for token in (oracle['adapter'], 'torso_faces=30304 margin_mm=3', 'drag=30 warmup=45',
                          'pose_rate=24 hold=false', 'samples=165 '):
                require(token in text, 'missing '+token)
            x = np.fromfile(path, '<f4').reshape(166, 1113, 3)
            run.update(adapter=oracle['adapter'], sha256=digest(path))
            if not tail:
                baseline = x
                run['vs_r2'] = compare(np.fromfile(ref/(name+'.f32'), '<f4').reshape(x.shape), x)
            else:
                run['vs_gs'] = compare(baseline, x)
            local = budget.assess(x.astype(float), mode, binding, None, run)
            budget.geometry(local, binding, torso, top, run)
            for key, limit in budget.LIMITS.items():
                if key in run['motion']:
                    require(run['motion'][key] <= limit, key+' exceeded')
            print(mode, solver, run['motion'], flush=True)


def online(args, report):
    import av
    from verify_live_skirt import inspect
    from verify_turn import image, preview
    ref = args.reference
    old = json.loads((ref/'report.json').read_bytes())
    require(old['experiment'] == 'R4-live' and old['status'] == 'PASS', 'wrong R4 reference')
    require(all(digest(p0.ASSETS/name) == h for name, h in old['assets'].items()), 'changed assets')
    for folder in ('gs', 'direct' if args.direct else 'tail64'):
        out = args.output/folder
        out.mkdir()
        run = dict(tail64=folder=='tail64', direct=folder=='direct', adapter=old['adapter'])
        report['runs'].append(run)
        cmd = [args.binary.resolve(), '--live-skirt', '--turn-tick', '0', '--turn-end', '120',
               '--view', 'motion', '--samples', '1', '--width', '384', '--height', '448',
               '--output', (out/'moving').resolve()]
        if folder != 'gs':
            cmd.append('--skirt-direct-bvh' if args.direct else '--skirt-tail64')
        text = execute(cmd, out/'live.log', run)
        require(old['adapter'] in text and text.count('Live skirt split vertices=1135 particles=1113') == 1,
                'wrong device or split mesh')
        run['rows'] = inspect(out, ref)
        for t, row in enumerate(run['rows']):
            expected = image(ref, 'moving', t).tobytes()
            require(image(out, 'moving', t).tobytes() == expected, f'{folder} RGB mismatch tick={t}')
            row['rgb_equal_r4'] = True
        print(folder, '121 RGB exact', flush=True)
    video = args.output/'motion.mp4'
    title = 'ONLINE GS 24x4 DIRECT BVH' if args.direct else 'ONLINE GS 24x4 TAIL64'
    preview(out, video, ('ONLINE GS 24x4', title), previous=args.output/'gs')
    with av.open(str(video)) as f:
        times = [frame.pts*frame.time_base for frame in f.decode(video=0)]
    require(len(times) == 484 and all(t*60 == i for i, t in enumerate(times)), 'wrong timestamps')
    report.update(video_sha256=digest(video), decoded=len(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online', action='store_true')
    parser.add_argument('--direct', action='store_true', help='compare near-child descent instead of tail64')
    for key in ('binary', 'reference', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    experiment = 'R6b' if args.direct else 'R5b'
    report = dict(experiment=experiment+('-live' if args.online else ''), status='FAIL', command=sys.orig_argv,
                  revision=p0.revision(), performance='unverified', runs=[])
    try:
        report.update(binary=digest(args.binary), verifier=digest(Path(__file__)),
                      reference=digest(args.reference/'report.json'), body=digest(p0.ASSETS/p0.BODY))
        require(report['body'] == p0.EXPECTED[p0.BODY], 'wrong P0 body')
        (online if args.online else numeric)(args, report)
        report['status'] = 'PASS'
    except Exception as exc:
        report.update(error=f'{type(exc).__name__}: {exc}')
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    summary = {**report, 'runs': [{k:v for k,v in r.items() if k not in ('command','rows')} for r in report['runs']]}
    (args.output/'summary.txt').write_text(json.dumps(summary, indent=2)+'\n')
    print(report.get('error', report['status']))
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
