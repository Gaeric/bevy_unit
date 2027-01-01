"""Offline HS2 physics asset and motion probes, without loading Bevy."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from physics_assets import SKIRT, TOP, inspect_body, inspect_hair


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
ASSETS = ROOT / 'assets/materials'
BODY = 'hs2_body_greybox_mini_2.glb'
HAIR = 'hs2_realtime.bin'
GROOM = 'hs2_groom.bin'
EXPECTED = {
    BODY: 'cbdeb37c4e32f6b6ec0b442de568be4f7ff5699ba8a3b881a4d9922641e115b4',
    HAIR: '2cd872ff1b90dc9575e9348e7c70d13abd02fe12389b6446d9196f4070535512',
    GROOM: '660cfa4f0ba3d538ed2943b8f4625d13f238dcacd065e8accbfa0485167804c1',
}


def baseline(name, data):
    if name == BODY:
        yield 'nodes/skins/animations', [data[k] for k in ('nodes', 'skins', 'animations')], [7, 0, 0]
        for part, expected, rings in [(SKIRT, [1135, 2122, 3, 1113, 1], [42, 62]),
                                      (TOP, [3103, 4622, 116, 2354, 1], [30, 29, 29])]:
            raw, candidate = data[part]['raw'], data[part]['candidate']
            yield part, [raw['vertices'], raw['triangles'], raw['components'],
                         candidate['vertices'], candidate['components']], expected
            yield f'{part} rings (high first)', [r['vertices'] for r in candidate['boundaries']], rings
    elif name == HAIR:
        yield 'hair mesh', [data['vertices'], data['triangles'], data['tail_vertices']], [15589, 23856, 3081]
        yield 'tail rings', [lock['rings'] for lock in data['locks']], [29]*13
        yield 'tail wisps', len(data['wisps']), 13
        yield 'static cap winding exceptions', len(data['cap_winding_edges']), 25


def inspect(path, expected):
    try:
        blob = path.read_bytes()
    except OSError as exc:
        return dict(status='BLOCKED', errors=[str(exc)])
    digest = sha256(blob).hexdigest()
    errors = []
    result = dict(sha256=digest, bytes=len(blob), errors=errors)
    if digest != expected:
        errors.append(f'SHA-256 expected {expected}, got {digest}')
    if path.name != GROOM:
        try:
            data = inspect_body(blob) if path.name == BODY else inspect_hair(blob)
            result['geometry'] = data
            for field, actual, target in baseline(path.name, data):
                if actual != target:
                    errors.append(f'{field}: expected {target}, got {actual}')
        except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
            errors.append(f'{type(exc).__name__}: {exc}')
    result['status'] = 'FAIL' if errors else 'PASS'
    return result


def revision():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                       timeout=5, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None  # A source archive still has the exact probe fingerprints.


def audit(folder):
    inputs = {name: inspect(folder / name, digest) for name, digest in EXPECTED.items()}
    states = {item['status'] for item in inputs.values()}
    status = 'FAIL' if 'FAIL' in states else 'BLOCKED' if 'BLOCKED' in states else 'PASS'
    sources = {file: sha256((TOOLS / file).read_bytes()).hexdigest()
               for file in ('physics_assets.py', 'verify_physics.py')}
    return dict(experiment='P0', status=status, inputs=inputs, revision=revision(),
                probe_sha256=sources, python=sys.version.split()[0], command=sys.orig_argv)


def summary(report):
    yield f"P0 {report['status']} (offline geometry only)"
    for name, result in report['inputs'].items():
        yield f"{result['status']} {name}"
        for error in result['errors']:
            yield f'  {error}'
        if 'geometry' not in result:
            continue
        data = result['geometry']
        if name == BODY:
            for part in (SKIRT, TOP):
                raw, candidate = data[part]['raw'], data[part]['candidate']
                rings = [r['vertices'] for r in candidate['boundaries']]
                yield (f"  {part}: {raw['vertices']} -> {candidate['vertices']} vertices; "
                       f"{raw['components']} -> {candidate['components']} components; rings {rings}")
        else:
            yield f"  tail: {len(data['locks'])} locks, {len(data['wisps'])} wisps"
            yield f"  static cap: {len(data['cap_winding_edges'])} same-direction shared edges"


def motion_probe():
    source = TOOLS.parent / 'src/motion.rs'
    report = dict(experiment='P1', trajectory='v1', status='FAIL', backend='CPU f64',
                  tick_hz=60, subdivisions=4, tolerance_m=1e-12, command=sys.orig_argv,
                  revision=revision(), probe_sha256={})
    try:
        for path in (source, Path(__file__)):
            report['probe_sha256'][path.name] = sha256(path.read_bytes()).hexdigest()
        report['rustc'] = subprocess.check_output(['rustc', '--version'], text=True, timeout=5).strip()
        with TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'motion'
            for cmd in (['rustc', '--edition', '2024', '--test', source, '-o', binary],
                        [binary, '--test-threads=1', '--nocapture']):
                run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, timeout=30)
                if run.returncode:
                    report['error'] = run.stdout or f'exit {run.returncode}'
                    return report
    except OSError as exc:
        report.update(status='BLOCKED', error=str(exc))
        return report
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        report['error'] = str(exc)
        return report
    report['log'] = run.stdout
    cases = [f'{motion} {cadence}' for motion in ('Still', 'Turn', 'Lift', 'SmoothTurn')
             for cadence in ('[1]', '[2]', '[4]', '[1, 2, 11, 1, 5]')]
    tests = ['cadence_and_geometry', 'frame_end_reuse_is_detected',
             'teleport_discards_history_and_fractional_time']
    missing = [case for case in cases if run.stdout.count(f'verified {case} steps=2400\n') != 1]
    missing.extend(test for test in tests if f'test tests::{test} ...' not in run.stdout)
    if missing or '3 passed; 0 failed; 0 ignored;' not in run.stdout:
        report['error'] = f'incomplete motion checks: {missing}; see log'
    else:
        report.update(status='PASS', ticks_per_case=600, cases=cases)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['assets', 'motion'])
    parser.add_argument('--output', type=Path, required=True, help='new run directory')
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        if args.experiment == 'assets':
            report = audit(ASSETS)
            text = '\n'.join(summary(report)) + '\n'
        else:
            report = motion_probe()
            text = f"P1 {report['status']} (offline motion only)\n"
            text += report.get('error', report.get('log', '')) + '\n'
        payload = json.dumps(report, indent=2, allow_nan=False, sort_keys=True)
        (args.output / 'report.json').write_text(payload + '\n', encoding='utf-8')
        (args.output / 'summary.txt').write_text(text, encoding='utf-8')
    except OSError as exc:
        parser.error(str(exc))
    print(text, end='')
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
