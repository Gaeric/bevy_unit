"""H3b: isolate temple curl motion in the actual online character renderer."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import av
import numpy as np
from PIL import ImageChops

from physics_assets import require
from verify_curls import digest
from verify_physics import ASSETS, BODY, EXPECTED, HAIR, ROOT, revision
from verify_turn import delta, image, pixels, preview


def capture(out, binary, report, fringe=False):
    view = 'portrait' if fringe else 'curl-turn'
    adapters = set()
    for name, moving, sequence, shadows in [('rigid', False, True, True), ('moving', True, True, True),
                                            ('seek', True, False, True), ('inert', False, False, True),
                                            ('lit', True, False, False),
                                            ('control', False, False, False)]:
        dest = out/(name if sequence else name+'.png')
        command = [str(binary), '--view', view, '--samples', '1', '--width', '384',
                   '--height', '448', '--output', str(dest)]
        command += (['--live-skirt', '--turn-tick', '0', '--turn-end', '120'] if sequence
                    else ['--turn-tick', '64'])
        if moving or fringe:
            command.append('--dynamic-curls')
        if fringe and moving:
            command.append('--dynamic-fringe')
        if not shadows:
            command.append('--no-hair-shadow')
        report['shots'][name] = command
        log = out/(name+'.log')
        with log.open('x') as stream:
            subprocess.run(command, cwd=ROOT, check=True, timeout=420, stdout=stream,
                           stderr=subprocess.STDOUT, env=dict(os.environ, NO_COLOR='1', RUST_LOG=(
                               'warn,hs2_head=info,bevy_cloth::prepare=info,'
                               'bevy_cloth::solver::tick=debug,bevy_render::renderer=info')))
        text = log.read_text()
        adapter = re.search(r'AdapterInfo \{ (.+?) \}', text)
        require(adapter and text.count(' bake complete (v0)') == 5 and
                text.count('Saved ') == (121 if sequence else 1), f'incomplete capture: {name}')
        adapters.add(adapter[1])
        require(('Turn: dynamic curls enabled' in text) == (moving or fringe) and
                ('Turn: dynamic fringe enabled' in text) == (moving and fringe) and
                f'rigid_tail=false, hair_shadow={str(shadows).lower()}' in text, f'wrong mode: {name}')
        if sequence:
            ticks = re.findall(r'Live skirt tick (\d+) sequence=(\d+)', text)
            require([(int(i), int(j)) for i, j in ticks] == [(i, i+45) for i in range(121)] and
                    list(map(int, re.findall(r'Rigid batch recorded sequence=(\d+)', text))) == list(range(1, 166))
                    and list(map(int, re.findall(r'Requesting turn tick (\d+)', text))) == list(range(121))
                    and 'substeps=24 iterations=4' in text and 'solver=ColoredGs' in text
                    and 'Live skirt split vertices=1135 particles=1113' in text, 'wrong live sequence')
    require(len(adapters) == 1, 'adapter mismatch')
    report['adapter'] = adapters.pop()


def require_same_response(a, b, inert, seek):
    live = np.asarray(b, dtype=np.int16) - np.asarray(a, dtype=np.int16)
    single = np.asarray(seek, dtype=np.int16) - np.asarray(inert, dtype=np.int16)
    require(np.array_equal(live, single), 'curl response differs on seek')


def inspect(out, report):
    rows = report['frames'] = []
    for tick in range(121):
        a, b = (image(out, name, tick) for name in ('rigid', 'moving'))
        diff = delta(a, b)
        changed = pixels(diff, 8)
        rows.append(dict(tick=tick, changed=changed))
        if tick <= 30:
            require(a.tobytes() == b.tobytes(), f'changed rest at {tick}')
        if tick == 64:
            seek, inert = image(out, 'seek'), image(out, 'inert')
            report['seek_pixels'] = pixels(delta(b, seek), 3)
            report['control_seek_pixels'] = pixels(delta(a, inert), 3)
            # Measure the pre-existing history difference separately. The effect
            # of enabling curls must match exactly, including signed RGB changes.
            require_same_response(a, b, inert, seek)
            require(max(report['seek_pixels'], report['control_seek_pixels']) <= 8, 'whole image seek mismatch')
            no_shadow = delta(image(out, 'lit'), image(out, 'control'))
            mask = no_shadow.point(lambda d: 255 if d <= 1 else 0)
            report.update(geometry_pixels=pixels(no_shadow, 8), shadow_pixels=pixels(ImageChops.multiply(diff, mask), 8))
            require(report['geometry_pixels'] > 100, 'no motion without shadows')
        if 61 <= tick <= 66:
            require(changed >= 100 and pixels(delta(previous, b), 8) >= 30, f'frozen at {tick}')
        previous = b
    report.update(peak=max(rows[60:], key=lambda r: r['changed']), final=rows[-1]['changed'])
    require(report['final'] < report['peak']['changed']*.2, 'not settling')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--fringe', action='store_true', help='compare fringe motion with H3b curls on both sides')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='H3d' if args.fringe else 'H3b', status='FAIL', command=sys.orig_argv,
                  revision=revision(), shots={})
    try:
        report['sha256'] = {p.name: digest(p) for p in (args.binary, Path(__file__), ASSETS/BODY, ASSETS/HAIR)}
        require(all(report['sha256'][name] == EXPECTED[name] for name in (BODY, HAIR)), 'changed assets')
        capture(out, args.binary.resolve(), report, args.fringe)
        inspect(out, report)
        video = out/('fringe.mp4' if args.fringe else 'curls.mp4')
        preview(out, video, ('H3b CURLS', '+ FRINGE & SIDES') if args.fringe else ('RIGID CURLS', 'DYNAMIC CURLS'))
        with av.open(str(video)) as f:
            times = [frame.pts*frame.time_base for frame in f.decode(video=0)]
        require(len(times) == 484 and all(t*60 == i for i, t in enumerate(times)), 'bad timestamps')
        report.update(status='PASS', decoded=len(times), video_sha256=digest(video))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    summary = json.dumps({k: v for k, v in report.items() if k not in ('shots', 'frames')}, indent=2)
    (out/'summary.txt').write_text(summary+'\n')
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(summary)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
