"""H3e: measure image sensitivity, not ground truth ambient occlusion."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_assets import accessor, glb, require
from verify_curls import digest
from verify_physics import ASSETS, HAIR, BODY, EXPECTED, revision
from verify_turn import image, delta, pixels


def validate_samples(rows, vertex_count):
    ids = set()
    for row in rows:
        key = int(row['tick']), int(row['vertex'])
        require(key not in ids and key[0] in (31, 32, 61, 62) and 0 <= key[1] < vertex_count,
                f'bad sample {key}')
        ids.add(key)
        a, b, d = (float(row[k]) for k in ('control', 'dynamic', 'drop'))
        require(0 <= a <= 1 and 0 <= b <= 1 and abs(d-(a-b)) < 1e-9, f'bad drop {key}')
    vertices = {v for _, v in ids}
    require(len(ids) == 136 and len(vertices) == 34 and 9314 in vertices, 'wrong ray samples')


def run(args, out, report):
    scene, buf = glb((ASSETS/BODY).read_bytes())
    p, = [p for m in scene['meshes'] for p in m['primitives']
          if scene['materials'][p['material']]['name'] == 'Head_']
    uv = np.array(accessor(scene, buf, p['attributes']['TEXCOORD_0'], 'VEC2'))
    tex = np.frombuffer((ASSETS/HAIR).read_bytes()[-512**2:], 'u1').reshape(512, 512)
    with (args.input/'occlusion.csv').open() as f:
        rows = list(csv.DictReader(f))
    validate_samples(rows, len(uv))
    report.update(binary=digest(args.binary), source=digest(Path(__file__)), rays=digest(args.input/'occlusion.csv'))
    require(all(digest(ASSETS/n) == EXPECTED[n] for n in (HAIR, BODY)), 'changed assets')
    y, x = np.mgrid[:512, :512] + .5
    for tick in [32, 31, 61, 62]:
        samples = [r for r in rows if int(r['tick']) == tick]
        require(len(set(r['vertex'] for r in samples)) == 34, 'missing vertices')
        patch = np.zeros_like(x)
        masks = {}
        for r in samples:
            i = int(r['vertex'])
            u, v = uv[i]*512
            mask = np.maximum(0, 1-((x-u)**2+(y-v)**2)/9)**2
            if i == 9314:
                masks['hot'] = mask*float(r['drop'])
            patch = np.maximum(patch, mask*float(r['drop']))
        masks['local'] = patch
        masks['off'] = np.ones_like(x)
        base = image(args.baseline, 'moving', tick)
        metrics = report['frames'][tick] = {}
        for mode in ['base', 'hot', 'local', 'off']:
            name = f'{tick}-{mode}'
            env = dict(os.environ, RUST_LOG='warn,hs2_head=info,bevy_render::renderer=info')
            env.pop('HS2_PROBE_CONTACT_R8', None)
            cmd = [args.binary, '--dynamic-curls', '--dynamic-fringe', '--turn-tick', str(tick),
                   '--view', 'portrait', '--width', '384', '--height', '448', '--samples', '1',
                   '--output', out/(name+'.png')]
            if mode != 'base':
                path = out/(name+'.r8')
                np.clip(np.rint(tex-255*masks[mode]), 0, 255).astype('u1').tofile(path)
                cmd.extend(['--contact-probe', path])
            with (out/(name+'.log')).open('x') as log:
                subprocess.run(cmd, check=True, timeout=150, stdout=log, stderr=subprocess.STDOUT, env=env)
            log_text = (out/(name+'.log')).read_text()
            require(log_text.count('Contact probe: ') == int(mode != 'base'), 'wrong probe mode')
            actual = image(out, name)
            if mode == 'base':
                require(actual.tobytes() == base.tobytes(), f'baseline mismatch {tick}')
            diff = delta(actual, base)
            diff.point(lambda a: min(255, 8*a)).save(out/(name+'-diff.png'))
            metrics[mode] = dict(peak=diff.getextrema()[1], changed=pixels(diff, 1), significant=pixels(diff, 8))
        require(metrics['off']['significant'] > 100, 'no contact response')
    report['status'] = 'MEASURED'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('binary', 'input', 'baseline', 'output'):
        parser.add_argument('--'+arg, required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='H3e', revision=revision(), status='FAIL', command=sys.orig_argv, frames={})
    try:
        run(args, out, report)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    text = json.dumps(report, indent=2)+'\n'
    (out/'report.json').write_text(text)
    (out/'summary.txt').write_text(text)
    print(report['status'], report.get('error'), report['frames'])
    sys.exit(int(report['status'] == 'FAIL'))
