"""R6: count BVH work on R2 end-of-tick queries, not live substep timings."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_assets import require
import verify_skirt_budget as budget
from verify_skirt_replay import digest
from verify_contact import prepare
from verify_physics import ASSETS, BODY, EXPECTED, ROOT, revision


def inputs(ref, out, report):
    blob = (ASSETS/BODY).read_bytes()
    old = json.loads((ref/'report.json').read_bytes())
    require(old['experiment'] == 'R2' and old['status'] == 'PASS' and digest(ASSETS/BODY) == EXPECTED[BODY],
            'wrong R2 or asset')
    prepare(out, blob)
    require(digest(out/'torso.bin') == digest(ref/'torso.bin'), 'changed body triangles')
    np.fromfile(out/'torso.bin','<f8').astype('<f4').tofile(out/'torso.f32')
    binding = budget.c1.build_map(budget.c1.read_skirt(blob))
    free = np.setdiff1d(np.arange(1113), binding.waist)
    require(len(free) == 1071, 'wrong free set')
    report['source'] = dict(body=EXPECTED[BODY], reference=digest(ref/'report.json'))
    for mode in ('sample','smooth'):
        trace = ref/(mode+'-24x4.f32')
        row, = [r for r in old['runs'] if r['name'] == trace.stem]
        require(digest(trace) == row['sha256'], 'changed trace')
        report['source'][mode] = row['sha256']
        world = np.fromfile(trace,'<f4').reshape(166,1113,3).astype(float)
        local = budget.assess(world, mode, binding, None, {})
        data = np.zeros((166,1071,4), '<f4')
        data[:,:,:3] = np.concatenate([world[:45],local])[:,free]
        data.view('<u4')[:,:,3] = 0xffffffff
        data.tofile(out/(mode+'.f32'))
    return free


def compare(full, actual, free, direct):
    require(actual.shape == full.shape == (166,1071,20), 'missing queries')
    require(np.isfinite(actual[:,:,:12].view('<f4')).all() and (actual[:,:,12] < 30304).all()
            and (actual[:,:,13] == 0).all(), 'invalid query')
    bad = np.argwhere(full[:,:,:14] != actual[:,:,:14])
    if len(bad):
        t, i, j = bad[0]
        raise ValueError(f'sequence={t} particle={free[i]} word={j}: {full[t,i,j]} != {actual[t,i,j]}')
    counts = actual[:,:,16:].astype(np.int64)
    require((counts > 0).all(), 'missing counters')
    boxes, triangles, visits, pops = counts.transpose(2,0,1)
    if direct:
        before = full[:,:,16:].astype(np.int64)
        require(np.array_equal(counts[:,:,1:3], before[:,:,1:3]), 'changed visited nodes or leaves')
        require((visits > pops).all() and np.array_equal(visits-pops, before[:,:,0]-boxes),
                'wrong direct descent')
    result = {}
    for k, x in zip(('bounds','triangle_tests','nodes','stack_pops'), (boxes,triangles,visits,pops)):
        t,i = np.unravel_index(x.argmax(),x.shape)
        result[k] = dict(total=int(x.sum()), mean=float(x.mean()), p50=float(np.median(x)),
                         p95=float(np.percentile(x,95)), peak=int(x[t,i]), sequence=int(t), particle=int(free[i]))
    return result


def run(ref, out, report):
    free = inputs(ref, out, report)
    cmd = ['cargo','test','--locked','-j','2','-p','bevy_cloth','--lib','hs2_bvh_query_gpu','--','--ignored','--nocapture']
    report['probe'] = cmd
    with (out/'probe.log').open('x') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, timeout=240,
                       env=dict(os.environ, HS2_BVH_DIR=str(out)))
    text = (out/'probe.log').read_text()
    require('1 passed; 0 failed;' in text and 'far winner, tie and invalid hint passed' in text, 'missing controls')
    for key in ('adapter','nodes'):
        report[key], = [s for s in text.splitlines() if s.startswith(key+'=')]
    for mode in ('sample','smooth'):
        rows = report[mode] = {}
        for variant in ('full','direct','hint','combined','stale'):
            path = out/f'{mode}-{variant}.u32'
            actual = np.fromfile(path,'<u4').reshape(166,1071,20)
            if variant == 'full':
                full = actual
                require((full[:,:,18] == full[:,:,19]).all(), 'wrong baseline')
                rows['same_previous_face'] = float((full[:-1,:,12] == full[1:,:,12]).mean())
            rows[variant] = compare(full, actual, free, variant=='direct')
            rows[variant]['sha256'] = digest(path)
        for variant in ('direct','hint','combined','stale'):
            rows[variant]['saving_pct'] = {k:100*(1-rows[variant][k]['total']/rows['full'][k]['total'])
                                           for k in ('bounds','triangle_tests','nodes','stack_pops')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = ROOT/'bevy_cloth/src/collision'
    report = dict(experiment='R6', status='FAIL', revision=revision(), command=sys.orig_argv,
                  queries_per_action=166*1071, scope='isolated tick endpoints; no timing',
                  code={p.name:digest(p) for p in (Path(__file__),src/'bvh_probe.rs',src/'bvh_query.wesl')})
    try:
        run(args.reference, out, report)
        report['status'] = 'PASS'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    (out/'report.json').write_text(text)
    (out/'summary.txt').write_text(text)
    print(report['status'], report.get('error'))
    sys.exit(int(report['status'] != 'PASS'))
