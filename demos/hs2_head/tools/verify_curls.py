"""H3: compare a residual backbone with full centerline FTL on the same Turn."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_assets import require
from verify_contact import prepare
from verify_physics import ASSETS, BODY, EXPECTED, HAIR, ROOT, TOOLS, revision


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare_surfaces(out, report):
    prepare(out, (ASSETS/BODY).read_bytes())
    heading = np.fromfile(out/'head.bin', '<f8').reshape(-1, 3, 3)
    # Match check_realtime_geometry.ears, in metres and on both sides.
    mask = np.zeros(len(heading), bool)
    for side in (-1, 1):
        tri = heading * [side, 1, 1]
        mask |= ((tri.max(1) >= [.072, 1.831, -.056]) &
                 (tri.min(1) <= [.1, 1.904, -.0075])).all(1)
    report['ear_faces'] = int(mask.sum())
    require(mask.any(), 'empty ear patch')
    heading[mask].tofile(out/'ear.bin')


def probe(out, report):
    prepare_surfaces(out, report)
    cmd = ['cargo', 'test', '--locked', '-j', '2', '-p', 'hs2_head', 'measure_curls', '--', '--ignored']
    report['probe_command'] = cmd
    with (out/'probe.log').open('x') as log:
        subprocess.run(cmd, check=True, cwd=ROOT, timeout=600, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, HS2_CURL_DIR=str(out)))
    require('measure_curls ... ok' in (out/'probe.log').read_text(), 'probe not executed')


def clearance(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    expected = [(t, s, p) for t in range(121) for s in range(2) for p in ('head', 'torso', 'ear')]
    require([(int(r['tick']), int(r['side']), r['part']) for r in rows] == expected, 'missing samples')
    for r in rows:
        d = float(r['gap_m'])
        require(np.isfinite(d) and d >= 0 and int(r['contacts']) >= 0 and
                (d <= 1e-9) == (int(r['contacts']) > 0), f'bad sample {r}')
        key = r['part'] + r['side']
        if key not in result or d < float(result[key]['gap_m']):
            result[key] = r
    return result


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    length = norm(x)
    require((length > 1e-8).all(), 'collapsed vector')
    return x / length[..., None]


def angle(a, b):
    return np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(-1), -1, 1)))


def peak(x):
    idx = np.unravel_index(x.argmax(), x.shape)
    return dict(value=float(x[idx]), index=list(map(int, idx)))


def inspect(data):
    require(data.shape == (121, 2, 1571, 9) and np.isfinite(data).all(), 'invalid frame data')
    p, normal, tangent = np.split(data.astype(float), 3, -1)
    p *= 100  # display units -> mm
    rings = p[:, :, :819].reshape(121, 2, 91, 9, 3)
    require(np.array_equal(rings[..., 0, :], rings[..., 8, :]), 'open seam')
    require((p[:31] == p[0]).all() and (rings[:, :, :16] == rings[0, :, :16]).all(), 'root drift')
    require(abs(norm(normal)-1).max() < 1e-5 and abs(norm(tangent)-1).max() < 1e-5, 'bad direction')
    center = rings[:, :, :, :8].mean(3)
    tip = center[:, :, -1]
    axis = unit(np.cross([0, 1, 0], tip[0]))
    offset = ((tip - tip[0])*axis).sum(-1)
    delta = np.diff(center, axis=2)
    turn = angle(delta[:, :, :-1], delta[:, :, 1:])
    # Signed projected swept area of the main coils. Never sum across mirror sides.
    coil = center[:, :, 25:71][:, :, :, [0, 2]]
    x, z = (coil-coil.mean(2, keepdims=True)).transpose(3, 0, 1, 2)
    signed = (x[:, :, :-1]*z[:, :, 1:] - z[:, :, :-1]*x[:, :, 1:]).sum(-1)
    require((abs(signed[0]) > 1).all(), 'no rest coils')
    return dict(lag_mm=(-offset[31:61].min(0)).tolist(), rebound_mm=offset[61:].max(0).tolist(),
                final_mm=norm(tip[-1]-tip[0]).tolist(), coil_ratio_min=float((signed/signed[0]).min()),
                coil_ratio_max=float((signed/signed[0]).max()),
                bend_change_deg=peak(abs(turn-turn[0])),
                segment_strain=peak(abs(norm(delta)/norm(delta[0])-1)),
                arc_strain=peak(abs(norm(delta).sum(-1)/norm(delta[0]).sum(-1)-1)),
                normal_step_deg=peak(angle(normal[1:], normal[:-1])),
                tangent_step_deg=peak(angle(tangent[1:], tangent[:-1])),
                step_mm=peak(norm(np.diff(p, axis=0))))


def failures(m):
    # Prototype quality gates, not physical constants. Separate motion from clearance.
    return [label for label, bad in {
        'frozen': min(m['lag_mm'] + m['rebound_mm']) < .5,
        'unsettled': max(m['final_mm']) > .25,
        'coil': m['coil_ratio_min'] < .8 or m['coil_ratio_max'] > 1.2,
        'bend': m['bend_change_deg']['value'] > 10,
        'arc': m['arc_strain']['value'] > .05,
        'flip': max(m[k+'_step_deg']['value'] for k in ('normal', 'tangent')) >= 30,
        'contact': any(int(r['contacts']) for r in m['nearest'].values()),
    }.items() if bad]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = TOOLS.parent/'src/realtime/tail'
    files = [ASSETS/BODY, ASSETS/HAIR, Path(__file__), TOOLS/'verify_contact.py', src.with_suffix('.rs'),
             src/'curls.rs', src/'dynamics.rs', src/'contact.rs', src/'contact/curl_probe.rs',
             TOOLS.parent/'src/motion.rs']
    report = dict(experiment='H3a', status='FAIL', revision=revision(), command=sys.orig_argv,
                  backend='CPU f64, f32 Mesh', ticks=[0, 120], hz=60, substeps=4, cases={})
    try:
        report['sha256'] = {p.name: digest(p) for p in files}
        for name in (BODY, HAIR):
            require(report['sha256'][name] == EXPECTED[name], f'changed asset {name}')
        probe(out, report)
        for n in (7, 91):
            path = out/f'{n}.f32'
            data = np.fromfile(path, '<f4').reshape(-1, 2, 1571, 9)
            case = report['cases'][str(n)] = inspect(data)
            case.update(nearest=clearance(out/f'{n}.csv'), mesh_sha256=digest(path))
            case['rejected'] = failures(case)
        require(not report['cases']['7']['rejected'], 'backbone failed quality gates')
        report['status'] = 'PASS'
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    (out/'report.json').write_text(text)
    (out/'summary.txt').write_text(text)
    print(text)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
