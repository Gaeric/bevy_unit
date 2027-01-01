"""H4: same smooth yaw with authored rigid meshes vs all live dynamics."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import av

from physics_assets import require
from verify_curls import digest
from verify_physics import ASSETS, BODY, HAIR, EXPECTED, revision
from verify_skirt_tail64 import schedule, uniforms
from verify_turn import delta, image, pixels, preview


def capture(binary, out, view, report, direct=False):
    env = dict(os.environ, NO_COLOR='1', RUST_LOG='warn,hs2_head=info,bevy_cloth::prepare=info,'
               'bevy_cloth::solver::tick=debug,bevy_cloth::solver::rigid_batch=debug,bevy_render::renderer=info')
    env.pop('HS2_PROBE_CONTACT_R8', None)
    for name in ['rigid', 'moving'] + (['seek'] if view == 'portrait' else []):
        live = name == 'moving'
        sequence = name != 'seek'
        dest = out/(name if sequence else 'seek.png')
        cmd = [str(binary), '--view', view, '--samples', '1', '--width', '384', '--height', '448',
               '--output', str(dest), '--smooth-turn', '--turn-tick', '0' if sequence else '40']
        if sequence:
            cmd += ['--turn-end', '120']
        if live:
            cmd += ['--live-skirt']
            if direct:
                cmd += ['--skirt-direct-bvh']
        cmd += ['--rigid-tail'] if name == 'rigid' else ['--dynamic-curls', '--dynamic-fringe']
        report['shots'][name] = cmd
        path = out/(name+'.log')
        with path.open('x') as log:
            subprocess.run(cmd, check=True, timeout=480, stdout=log, stderr=subprocess.STDOUT, env=env)
        text = path.read_text()
        adapter = re.search(r'AdapterInfo \{ (.+?) \}', text)
        require(adapter and adapter[1] == report.setdefault('adapter', adapter[1]), 'wrong adapter')
        require(text.count(' bake complete (v0)') == 5 and 'Turn: smooth 60 degrees' in text
                and text.count('Readback ') == text.count('Saved ') == (121 if sequence else 1)
                and f'rigid_tail={str(name == "rigid").lower()}, hair_shadow=true' in text
                and all(('Turn: dynamic '+k+' enabled' in text) == (name != 'rigid') for k in ('curls','fringe'))
                and ('Live skirt split vertices=1135 particles=1113' in text) == live, f'wrong mode {name}')
        if sequence:
            require(list(map(int, re.findall(r'Requesting turn tick (\d+)', text))) == list(range(121)), 'wrong tick')
        if live:
            selected = re.findall(r'BVH sequence=(\d+) direct=(true|false)', text)
            require(selected == [(str(i), str(direct).lower()) for i in range(1,166)], 'BVH mode mismatch')
            report.update(schedule=schedule(text, False), uniforms=uniforms(text), direct=direct)
            ticks = re.findall(r'Live skirt tick (\d+) sequence=(\d+)', text)
            require([(int(i), int(j)) for i,j in ticks] == [(i, i+45) for i in range(121)] and
                    list(map(int, re.findall(r'Rigid batch recorded sequence=(\d+)', text))) == list(range(1,166)),
                    'wrong publication')
        print(view, name, 'captured', flush=True)


def inspect(out, view, report):
    rows = report['frames'] = []
    portrait = view == 'portrait'
    for tick in range(121):
        a, b = [image(out, name, tick) for name in ('rigid', 'moving')]
        diff = delta(a, b)
        if tick <= 30:
            require(not pixels(diff if portrait else diff.crop((0,0,384,200)), 3), 'changed rest hair')
        if tick == 40 and portrait:
            report['seek_pixels'] = pixels(delta(b, image(out, 'seek')), 3)
            require(report['seek_pixels'] <= 8, 'portrait seek mismatch')
        if tick > 60:
            require(not pixels(delta(prev_a, a), 3), f'rigid drift {tick}')
        step = delta(prev_b, b) if tick else delta(b, b)
        rows.append(dict(tick=tick, change=pixels(diff, 8), step=pixels(step, 8),
                         lower_step=pixels(step.crop((0,280,384,448)), 8),
                         upper_step=pixels(step.crop((0,0,384,200)), 8)))
        if tick in (40, 60, 64):
            diff.point(lambda d: min(255,d*4)).save(out/f'diff-{tick}.png')
        prev_a, prev_b = a, b
    require(max(r['change'] for r in rows[31:61]) > 100, 'no visible dynamics')
    for key in (['step'] if portrait else ['upper_step','lower_step']):
        first = sum(r[key] for r in rows[61:71]) / 10
        late = sum(r[key] for r in rows[91:]) / 30
        require(first > 0 and late < first, f'frozen or unsettled {key}: {first} -> {late}')
        report[key] = dict(after_stop=first, late=late)
    path = out/'smooth.mp4'
    preview(out, path, ('RIGID   /   SMOOTH TURN', 'LIVE   /   HAIR + SKIRT'))
    with av.open(str(path)) as stream:
        times = [f.pts*f.time_base for f in stream.decode(video=0)]
    require(len(times) == 484 and all(t*60 == i for i,t in enumerate(times)), 'wrong video time')
    report.update(decoded=len(times), video=digest(path), peak=max(rows, key=lambda r:r['change']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--view', choices=['motion','portrait'], required=True)
    parser.add_argument('--direct-reference', type=Path, help='enable direct BVH and require H4 equality')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='H4-view', status='FAIL', command=sys.orig_argv, revision=revision(), shots={})
    try:
        assets = {k:digest(ASSETS/k) for k in (BODY, HAIR)}
        require(all(EXPECTED[k] == v for k,v in assets.items()), 'asset changed')
        report.update(binary=digest(args.binary), assets=assets, verifier=digest(Path(__file__)))
        ref = args.direct_reference
        capture(args.binary.resolve(), out, args.view, report, direct=ref is not None)
        if ref is not None:
            old = json.loads((ref/'report.json').read_bytes())
            require(old['status'] == 'PASS' and old['experiment'] == 'H4-view' and
                    old['adapter'] == report['adapter'] and old['assets'] == assets, 'wrong H4 baseline')
            for name in ('rigid', 'moving'):
                for tick in range(121):
                    require(image(ref,name,tick).tobytes() == image(out,name,tick).tobytes(),
                            f'H4 mismatch {name} tick={tick}')
            report.update(experiment='R6b-H4', reference=digest(ref/'report.json'), rgb_exact=242)
        inspect(out, args.view, report)
        report['status'] = 'PASS'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    summary = {k:v for k,v in report.items() if k not in ('frames','shots')}
    (out/'summary.txt').write_text(json.dumps(summary, indent=2)+'\n')
    print(report['status'], report.get('error'))
    sys.exit(int(report['status'] != 'PASS'))
