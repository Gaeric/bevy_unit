"""X1: discrete triangle clearance on the final rendered ponytail, no window required."""

import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

from physics_assets import accessor, glb, require, transform
from verify_physics import ASSETS, BODY, EXPECTED, HAIR, ROOT, TOOLS, revision


PARTS = {'head': ('Head_', 24100), 'torso': ('Torso_', 30304)}


def prepare(folder, blob):
    doc, buf = glb(blob)
    node, = [doc['nodes'][i] for i in doc['scenes'][0]['nodes']
             if doc['nodes'][i].get('name') == 'o_body_cf']
    primitives = doc['meshes'][node['mesh']]['primitives']
    for part, (material, count) in PARTS.items():
        prim, = [p for p in primitives if doc['materials'][p['material']]['name'] == material]
        require(prim.get('mode', 4) == 4, f'{material}: not triangles')
        points = [transform(node, p) for p in accessor(doc, buf, prim['attributes']['POSITION'], 'VEC3')]
        indices = accessor(doc, buf, prim['indices'], 'SCALAR')
        require(len(indices) == count * 3, f'{material}: wrong triangle count')
        with (folder / f'{part}.bin').open('xb') as output:
            for i, in indices:
                require(i < len(points) and all(map(math.isfinite, points[i])), f'{part} vertex {i}')
                output.write(struct.pack('<3d', *points[i]))


def summarize(path):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    result = {}
    require(len(rows) == 242, 'missing or extra samples')
    for part, (_, count) in PARTS.items():
        series = [r for r in rows if r['part'] == part]
        require([int(r['tick']) for r in series] == list(range(121)), f'{part}: wrong ticks')
        worst = min(series, key=lambda r: float(r['gap_m']))
        run = longest = 0
        for r in series:
            gap, hits = float(r['gap_m']), int(r['contacts'])
            require(math.isfinite(gap) and gap >= 0 and hits >= 0 and (hits > 0) == (gap <= 1e-9),
                    f'inconsistent distance: {r}')
            require(0 <= int(r['lock']) < 13 and 0 <= int(r['body_face']) < count and
                    0 <= int(r['hair_face']) < 23856 and r['kind'] in ('tube', 'wisp'), f'bad ID: {r}')
            run = run + 1 if hits else 0
            longest = max(longest, run)
        motion = [float(r['motion_m']) for r in series]
        require(all(math.isfinite(d) and d >= 0 for d in motion) and max(motion[:31]) < 1e-6
                and max(motion[31:61]) > .001 and max(motion[61:]) > .001, f'{part}: bad motion')
        peak = max(series, key=lambda r: int(r['contacts']))
        touching = [r for r in series if int(r['contacts'])]
        result[part] = dict(min_mm=float(worst['gap_m'])*1000, rest_mm=float(series[0]['gap_m'])*1000,
                            nearest=worst, peak_pairs=int(peak['contacts']), peak_tick=int(peak['tick']),
                            touching_ticks=len(touching), longest=longest,
                            first_hit=touching[0] if touching else None, peak=peak,
                            pair_ticks=sum(int(r['contacts']) for r in touching),
                            reentries=sum(int(b['tick']) > int(a['tick']) + 1
                                          for a, b in zip(touching, touching[1:])))
    return result


def guide_metrics(path):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == 3 * 480, 'missing guide samples')
    metrics = {}
    for case in ('clear', 'off', 'on'):
        series = [r for r in rows if r['case'] == case]
        require([int(r['step']) for r in series] == list(range(1, 481)), f'{case}: wrong steps')
        for r in series:
            t = int(r['step']) / 4
            shift = 0 if case == 'clear' else .055 * max(0, min(1, (t-30)/30, (105-t)/30))
            require(abs(float(r['shift_m']) - shift) < 1e-12, f'wrong back pose: {r}')
            require(all(math.isfinite(float(v)) and float(v) >= 0 for k, v in r.items()
                        if k != 'case'), f'bad guide sample: {r}')
            require(0 <= int(r['intrusions']) <= 182 and int(r['corrections']) ==
                    (0 if case == 'off' else int(r['intrusions'])), f'bad response: {r}')
        peaks = {}
        for key in ('strain', 'velocity_error_mps', 'speed_mps', 'inward_mps', 'max_push_m', 'residual_m'):
            peak = max(series, key=lambda r: float(r[key]))
            peaks[key] = dict(value=float(peak[key]), step=int(peak['step']))
        corrections = sum(int(r['corrections']) for r in series)
        intrusions = sum(int(r['intrusions']) for r in series)
        slip = sum(float(r['slip_m']) for r in series)
        metrics[case] = dict(steps=len(series), peaks=peaks, corrections=corrections,
                             intrusions=intrusions, total_slip_m=slip,
                             mean_slip_mm_per_intrusion=1000*slip/intrusions if intrusions else None)
    return metrics


def check_response(clear, off, on, guides):
    require(not any(p['peak_pairs'] for p in clear.values()), 'X1a contact')
    require(off['torso']['peak_pairs'] > 0, 'missing off crossing')
    require(off['head'] == clear['head'], 'off changed head clearance')
    require(not guides['clear']['intrusions'], 'proxy interferes with Turn')
    require(guides['off']['intrusions'] and guides['on']['corrections'] and
            guides['on']['peaks']['max_push_m']['value'] > 0, 'missing response')
    for case, data in guides.items():
        peaks = data['peaks']
        require(peaks['strain']['value'] < 1e-10, f'{case}: length error')
        require(peaks['velocity_error_mps']['value'] < 1e-10, f'{case}: stale velocity')
        if case != 'off':
            require(peaks['residual_m']['value'] <= 1e-9, f'{case}: residual capsule intrusion')
    require(not any(p['peak_pairs'] for p in on.values()), 'residual surface contact')


def negative_controls(clear, off, on, guides):
    # Swap measured arms to simulate a frozen back or a disconnected response.
    stale = {**guides['on']['peaks'], 'velocity_error_mps': {'value': .01}}
    cases = {
        'missing off crossing': (clear, on, guides),
        'residual surface contact': (off, off, guides),
        'missing response': (off, on, {**guides, 'on': guides['off']}),
        'on: stale velocity': (off, on, {**guides, 'on': {**guides['on'], 'peaks': stale}}),
    }
    for expected, args in cases.items():
        try:
            check_response(clear, *args)
        except ValueError as exc:
            require(str(exc) == expected, f'{expected}: unexpected rejection: {exc}')
        else:
            raise ValueError(f'accepted negative control: {expected}')
    return list(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='X1b', revision=revision(), command=sys.orig_argv, status='FAIL',
                  backend='CPU f64, f32 Mesh', trajectory='v1 Turn 0..120', tolerance_m=1e-9, sha256={},
                  contact=dict(shift='torso -Z linear 0..55 mm ticks 30..60; return 75..105',
                               axis_mm='(-65,1650,283)..(65,1650,283)', radius_mm=400,
                               allowance_mm=26, friction=0, guide_hz=240, surface_hz=60))
    try:
        files = ['tools/verify_contact.py', 'tools/physics_assets.py', 'src/realtime.rs',
                 'src/realtime/tail.rs', 'src/realtime/tail/contact.rs',
                 'src/realtime/tail/dynamics.rs', 'src/realtime/tail/capsule.rs',
                 'src/realtime/tail/tests.rs', 'src/motion.rs', 'tools/verify_physics.py']
        for name in files:
            report['sha256'][name] = sha256((TOOLS.parent / name).read_bytes()).hexdigest()
        for name in (BODY, HAIR):
            blob = (ASSETS / name).read_bytes()
            report['sha256'][name] = sha256(blob).hexdigest()
            require(report['sha256'][name] == EXPECTED[name], f'asset changed: {name}')
            if name == BODY:
                prepare(folder, blob)
        cmd = ['cargo', 'test', '-j', '2', '--locked', '-p', 'hs2_head',
               'realtime::tail::', '--', '--include-ignored', '--skip', 'measure_curls',
               '--skip', 'measure_fringe', '--test-threads=1']
        report['probe_command'] = cmd
        with (folder / 'probe.log').open('w') as log:
            subprocess.run(cmd, cwd=ROOT, env={**os.environ, 'HS2_CONTACT_DIR': str(folder)},
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        log = (folder / 'probe.log').read_text()
        for name in ('analytic_contacts', 'analytic_capsule', 'measure_turn'):
            require(f'::{name} ... ok' in log, f'missing test: {name}')
        report['results'] = summarize(folder / 'ticks.csv')
        report['off'] = summarize(folder / 'off.csv')
        report['on'] = summarize(folder / 'on.csv')
        report['guides'] = guide_metrics(folder / 'guides.csv')
        report['criteria'] = dict(off_torso='at least one pair', on_and_clear='no pairs',
                                  strain_lt=1e-10, velocity_error_lt_mps=1e-10,
                                  on_clear_guide_residual_max_m=1e-9,
                                  slip='measured only: tangential travel in moving torso frame '
                                       'at intruding node-substeps, different samples per arm')
        report['no_interference'] = 'Exact clear vs Turn guide states and mesh positions at 121 ticks; off guide states identical to Turn'
        arms = report['results'], report['off'], report['on'], report['guides']
        check_response(*arms)
        report['rejected_controls'] = negative_controls(*arms)
        report['status'] = 'PASS'
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
    except (ValueError, KeyError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    (folder / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = [report['status'] + ' X1b ' + report.get('error', '')]
    for case in ('results', 'off', 'on'):
        for part, data in report.get(case, {}).items():
            lines.append(f"{case} {part}: min {data['min_mm']:.4f} mm, "
                         f"{data['touching_ticks']} touching ticks, {data['pair_ticks']} pair-ticks")
    for case, data in report.get('guides', {}).items():
        peaks = data['peaks']
        lines.append(f"{case}: {data['corrections']} corrections, strain {peaks['strain']['value']:.3g}, "
                     f"velocity error {peaks['velocity_error_mps']['value']:.3g} m/s")
    text = '\n'.join(lines)
    (folder / 'summary.txt').write_text(text + '\n')
    print(text)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
