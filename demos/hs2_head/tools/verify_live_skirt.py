"""R4: verify split output receipts and compare one capture with C2f and optional R3."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import av

from physics_assets import require
from verify_physics import ASSETS, BODY, EXPECTED, HAIR, revision
from verify_skirt_replay import digest
from verify_turn import delta, image, pixels, preview


def inspect(folder, baseline):
    text = (folder/'live.log').read_text()
    require('solver=ColoredGs' in text and 'substeps=24 iterations=4' in text
            and 'Skirt bound:' not in text, 'wrong solver or trace enabled')
    require('rigid_tail=false, hair_shadow=true' in text, 'wrong tail or shadow mode')
    receipts = [int(n) for n in re.findall(r'Rigid batch recorded sequence=(\d+)', text)]
    require(receipts == list(range(1, 166)), 'missing, repeated or out-of-order render receipt')
    ticks = re.findall(r'Live skirt tick (\d+) sequence=(\d+)', text)
    require([(int(t), int(s)) for t, s in ticks] == [(i, i+45) for i in range(121)], 'wrong sequence')
    requests = [int(n) for n in re.findall(r'Requesting turn tick (\d+)', text)]
    require(requests == list(range(121)), 'wrong screenshot request order')
    require(text.count('Saved ') == 121 and text.count(' bake complete (v0)') == 5, 'incomplete render')
    rows = []
    for t in range(121):
        actual = image(folder, 'moving', t)
        diff = delta(actual, image(baseline, 'moving', t))
        lower = actual.crop((0, 280, 384, 448))
        step = pixels(delta(lower, previous), 8) if t else 0
        rows.append(dict(tick=t, changed=pixels(diff, 8), lower_step=step))
        require(not pixels(diff.crop((0, 0, 384, 200)), 8), f'upper frame mismatch {t}')
        require(rows[-1]['changed'] < 384*448*.005, f'large image difference {t}')
        if 61 <= t <= 66:
            require(step > 0, f'frozen skirt {t}')
        previous = lower
    require(sum(r['lower_step'] for r in rows[-30:]) < 30*10, 'late vibration')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'input', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--r3', type=Path, help='accepted R3 live capture, same adapter and C2f input')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cmd = [str(args.binary.resolve()), '--live-skirt', '--turn-tick', '0', '--turn-end', '120',
           '--view', 'motion', '--samples', '1', '--width', '384', '--height', '448',
           '--output', str(out/'moving')]
    report = dict(experiment='R4-live', revision=revision(), status='FAIL', command=cmd,
                  invocation=sys.orig_argv, verifier=digest(Path(__file__)))
    try:
        base = json.loads((args.input/'report.json').read_bytes())
        require(base['status'] == 'PASS' and base['experiment'] == 'H2+C2f', 'invalid baseline')
        assets = {name: digest(ASSETS/name) for name in (BODY, HAIR)}
        report.update(binary=digest(args.binary), baseline=digest(args.input/'report.json'), assets=assets)
        require(all(EXPECTED[name] == value for name, value in assets.items()), 'changed motion assets')
        with (out/'live.log').open('x') as log:
            subprocess.run(cmd, check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, NO_COLOR='1', RUST_LOG=(
                               'warn,hs2_head=info,bevy_cloth::prepare=info,'
                               'bevy_cloth::solver::tick=debug,bevy_render::renderer=info')))
        text = (out/'live.log').read_text()
        require(base['adapter'] in text, 'different adapter')
        require(text.count('Live skirt split vertices=1135 particles=1113') == 1
                and text.count('particles=1113 stretch=3235') == 1 and 'dynamic=42 ' in text,
                'missing split output or wrong particle topology')
        rows = report['frames'] = inspect(out, args.input)
        if args.r3:
            r3 = json.loads((args.r3/'report.json').read_bytes())
            require(r3['experiment'] == 'R3-live' and r3['status'] == 'PASS'
                    and r3['baseline'] == report['baseline'] and r3['adapter'] == base['adapter'],
                    'incompatible R3 baseline')
            require(inspect(args.r3, args.input) == r3['frames'], 'changed R3 baseline')
            comparison = inspect(out, args.r3)
            before = max(r['changed'] for r in r3['frames'])
            require(max(r['changed'] for r in rows) < before, 'no peak improvement vs R3')
            report.update(r3=digest(args.r3/'report.json'), r3_vs_c2f_peak=before,
                          r3_peak=max(comparison, key=lambda r: r['changed']))
            for row, old in zip(rows, comparison, strict=True):
                row['vs_r3'] = old['changed']
        report.update(adapter=base['adapter'], recorded=165, warmup=45, captured=len(rows))
        video = out/'motion.mp4'
        preview(out, video, ('C2f REPLAY', 'ONLINE XPBD'), previous=args.input)
        with av.open(str(video)) as f:
            times = [frame.pts*frame.time_base for frame in f.decode(video=0)]
        require(len(times) == 484 and all(t*60 == i for i, t in enumerate(times)), 'wrong timestamps')
        report.update(status='PASS', decoded=len(times), video_sha256=digest(video),
                      peak=max(rows, key=lambda r: r['changed']),
                      late_mean=sum(r['lower_step'] for r in rows[-30:])/30)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        report.update(error=str(exc))
    summary = json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'summary.txt').write_text(summary+'\n')
    print(summary)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
