"""H4: independently check combined smooth-turn hair, live split mesh and body contacts."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_assets import require
import verify_curls as curls
import verify_fringe as fringe
import verify_skirt_budget as budget
from verify_physics import ASSETS, BODY, EXPECTED, HAIR, ROOT, revision
from verify_curls import digest, norm, unit


PROBES = ('measure_fringe', 'split_output_gpu', 'interactive_reset')


def capture(out, report):
    curls.prepare_surfaces(out, report)
    top = budget.top_surface((ASSETS/BODY).read_bytes())
    top.triangles.astype('<f8').tofile(out/'top.bin')
    env = dict(os.environ, HS2_SMOOTH_PROBE='1', HS2_FRINGE_DIR=str(out), HS2_SPLIT_DUMP=str(out/'render.bin'),
               RUST_LOG='warn,bevy_cloth::prepare=info,bevy_render::renderer=info')
    report['commands'] = []
    for probe in PROBES:
        cmd = ['cargo', 'test', '-j', '2', '--locked', '-p', 'hs2_head', '--features', 'bevy_cloth',
               probe, '--', '--ignored', '--nocapture']
        report['commands'].append(cmd)
        with (out/(probe+'.log')).open('x') as log:
            subprocess.run(cmd, check=True, timeout=420, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def clearance(rows):
    sizes = dict(head=24100, torso=30304, top=4622, ear=1470)
    expected = [(i, group, part) for i in range(121) for group in ('tail','left','right') for part in sizes]
    require(len(rows) == len(expected), 'incomplete hair clearance')
    nearest = {}
    for r, key in zip(rows, expected):
        tick, group, part = key
        gap = float(r['gap_m'])
        require((int(r['tick']), r['group'], r['part']) == key and 0 <= int(r['body']) < sizes[part]
                and 0 <= int(r['hair']) < 23856, f'wrong clearance sample {r}')
        require(np.isfinite(gap) and gap > 1e-9 and int(r['contacts']) == 0, f'hair contact {r}')
        name = group+'_'+part
        if name not in nearest or gap < float(nearest[name]['gap_m']):
            nearest[name] = r
    return nearest


def ponytail(data):
    require(data.shape == (121,3081,9) and np.isfinite(data).all(), 'bad ponytail')
    p, n, t = np.split(data.astype(float), 3, -1)
    require((data[:31] == data[0]).all(), 'wrong tail rest')
    for v in (n,t):
        require(abs(norm(v)-1).max() < 1e-5 and curls.angle(v[1:], v[:-1]).max() < 30, 'tail frame flip')
    rings = p.reshape(121,13,237,3)[:,:,:203].reshape(121,13,29,7,3)*100
    require(np.array_equal(rings[...,0,:], rings[...,6,:]), 'tail seam')
    tip = rings[:,:,-1,:6].mean(2)
    offset = ((tip-tip[0])*unit(np.cross([0,1,0], tip[0]))).sum(2).mean(1)
    require(-offset[31:61].min() > 1 and offset[61:].max() > 1, 'missing tail response')
    require(abs(offset[91:]).max() < abs(offset[61:91]).max(), 'tail not settling')
    return dict(lag_mm=float(-offset.min()), rebound_mm=float(offset[61:].max()),
                lag_tick=int(offset.argmin()), rebound_tick=61+int(offset[61:].argmax()),
                final_tip_max_mm=float(norm(tip[-1]-tip[0]).max()))


def check_mesh(folder, ref, report):
    blob = (ASSETS/BODY).read_bytes()
    mesh = budget.c1.read_skirt(blob)
    binding = budget.c1.build_map(mesh)
    path = folder/'render.bin'
    dt = np.dtype([('tick','<u4'), ('xyz','<f4',(1135,3))])
    require(path.stat().st_size == 121*dt.itemsize, 'wrong mesh length')
    frames = np.fromfile(path, dt)
    require(np.array_equal(frames['tick'], np.arange(121)), 'wrong mesh ticks')
    world = frames['xyz'].astype(float)
    for a,b in budget.c1.check_seams(mesh, binding):
        require(np.array_equal(world[:,a], world[:,b]), f'open seam {a}/{b}')
    old = json.loads((ref/'report.json').read_bytes())
    trace = ref/'smooth-24x4.f32'
    oracle, = [r for r in old['runs'] if r['name'] == trace.stem]
    require(old['experiment'] == 'R2' and old['status'] == 'PASS' and digest(trace) == oracle['sha256']
            and digest(folder/'torso.bin') == digest(ref/'torso.bin'), 'invalid R2 reference')
    reference = np.fromfile(trace,'<f4').reshape(166,1113,3)[45:]
    # Across different GLB importers use the R2 end-to-end 0.1 mm bound, not
    # the split/direct 1 um bound (checked on the same inputs by the Rust probe).
    error = norm(world-reference[:,binding.render_to_particle])*1000
    report['vs_r2_mm'] = curls.peak(error)
    require(error.max() < .1, 'wrong action or pose')
    first = np.unique(binding.render_to_particle, return_index=True)[1]
    local = world[:,first] @ budget.rotations('smooth')
    waist = norm(local[:,binding.waist]-np.array(binding.rest_m)[list(binding.waist)])
    require(waist.max() < 1e-6, 'wrong pin pose')
    run = report['skirt'] = dict(name='smooth', waist_m=float(waist.max()), motion=budget.motion(local,binding.hem))
    torso = budget.geo.Surface(np.fromfile(folder/'torso.bin','<f8').reshape(-1,3,3))
    budget.geometry(local, binding, torso, budget.top_surface(blob), run)
    for k in ('peak_strain','max_area_loss','rest_d1_rms_mm','late_d1_rms_mm'):
        require(run['motion'][k] <= budget.LIMITS[k], 'excess '+k)


def inspect(folder, reference, report):
    for probe in PROBES:
        text = (folder/(probe+'.log')).read_text()
        require(f'::{probe} ... ok' in text and '1 passed; 0 failed;' in text, 'failed '+probe)
        if probe == 'split_output_gpu':
            report['split'], = [line for line in text.splitlines() if 'split rest + 121 frames' in line]
            report['adapter'] = next((line for line in text.splitlines() if 'AdapterInfo {' in line), 'not logged')
    files = ['clearance.csv','hits.csv','locks.f32','fringe.f32','render.bin','torso.bin','top.bin','head.bin','ear.bin']
    report['inputs'] = {n:digest(folder/n) for n in files}
    with (folder/'clearance.csv').open() as f:
        report['nearest'] = clearance(list(csv.DictReader(f)))
    with (folder/'hits.csv').open() as f:
        report['fringe_nearest'] = fringe.contacts(list(csv.DictReader(f)))
    locks = np.fromfile(folder/'locks.f32','<f4').reshape(121,6223,9)
    report['tail'] = ponytail(locks[:,:3081])
    m = report['curls'] = curls.inspect(locks[:,3081:].reshape(121,2,1571,9))
    m['nearest'] = {k:r for k,r in report['nearest'].items() if not k.startswith('tail_')}
    require(not curls.failures(m), f'curl gate {curls.failures(m)}')
    data = np.fromfile(folder/'fringe.f32','<f4').reshape(121,3428,9)
    report['fringe'] = fringe.inspect(data, smooth=True)
    check_mesh(folder, reference, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--inspect', type=Path, help='inspect a previous probe directory without running cargo')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='H4', revision=revision(), status='FAIL', command=sys.orig_argv,
                  verifier=digest(Path(__file__)), performance='unverified')
    try:
        assets = report['assets'] = {k:digest(ASSETS/k) for k in (BODY,HAIR)}
        require(all(v == EXPECTED[k] for k,v in assets.items()), 'wrong assets')
        if not args.inspect:
            capture(out, report)
        inspect(args.inspect or out, args.reference, report)
        report['status'] = 'PASS'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if 'skirt' in report:
        report['skirt'].pop('rows',None)
    (out/'summary.txt').write_text(json.dumps(report, indent=2)+'\n')
    print(report['status'], report.get('error'))
    sys.exit(int(report['status'] != 'PASS'))
