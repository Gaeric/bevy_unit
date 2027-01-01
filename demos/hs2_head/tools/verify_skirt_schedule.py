"""R5a: replay production GS topology, not numerical XPBD or GPU timings."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from physics_assets import require
import verify_physics as p0
import verify_skirt as c1


WIDTH, STEPS, ROUNDS = 64, 24, 4
CLOTH = p0.ROOT / 'bevy_cloth/src'
LIVE = p0.TOOLS.parent / 'src/realtime/live_skirt.rs'


def digest(data):
    return sha256(data).hexdigest()


def sources(report):
    paths = [LIVE, Path(__file__).resolve(), *[Path(m.__file__) for m in (p0, c1, c1.geo)],
             p0.ROOT / 'Cargo.lock', *(CLOTH / 'prepare' / f'{s}.rs' for s in ('mesh', 'bending', 'data')),
             *(CLOTH / 'solver' / s for s in ('tick.rs', 'pipeline.rs', 'layout.wesl', 'stretch.wesl',
                                              'bending.wesl', 'layout.rs', 'gpu.rs'))]
    report['source_sha256'] = {str(p.relative_to(p0.ROOT)): digest(p.read_bytes()) for p in paths}
    src = {p.name: p.read_text() for p in paths if p.suffix in ('.rs', '.wesl')}
    # Fail on drift in dispatch assumptions, rather than silently projecting R4 onto a new solver.
    for name, tokens in {
        'live_skirt.rs': ['const STEPS: usize = 24;', 'substeps: STEPS as u32', 'iterations: 4'],
        'pipeline.rs': ['const WORKGROUP_SIZE: u32 = 64;'],
        'stretch.wesl': ['@workgroup_size(64)', 'stretch_lambdas[index]'],
        'bending.wesl': ['@workgroup_size(64)', 'bend_lambdas[index]'],
        'tick.rs': ['for (color, range) in colors.iter().enumerate()', 'range.count.div_ceil(WORKGROUP_SIZE)',
                    '&schedule.stretch_colors', '&schedule.bend_colors', 'for substep in 0..self.substeps {\n            let encoder',
                    'self.buffers.clear_lambdas(encoder)', 'for _ in 0..self.iterations', 'self.sweep.record('],
        'gpu.rs': ['fn clear_lambdas(', 'clear_buffer(&stretch.lambdas', 'clear_buffer(&bend.lambdas'],
    }.items():
        rest = src[name]
        for token in tokens:
            _, found, rest = rest.partition(token)
            require(found, f'{name}: check scheduling assumption {token}')
    return src


def rust_probe(src, deps, binding, report):
    """Compile private functions verbatim via stdin. No plugin build, repo writes or GPU."""
    def item(file, signature):
        text = src[file + '.rs']
        start = text.index(signature)
        return text[start:text.index('\n}', start) + 2]

    mesh = src['mesh.rs']
    stretch = mesh[mesh.index('let stretch_constraints: Vec<_> = mesh_edges'):mesh.index('let tethers = match long_range')]
    code = '\n'.join([
        'use glam::{Vec3, DVec3}; use std::collections::{BTreeSet, BTreeMap};',
        *(item('layout', 'pub(crate) struct ' + s + ' {') for s in ('Particle', 'StretchConstraint', 'BendConstraint')),
        item('data', 'pub(crate) struct ConstraintColorRange {'), item('mesh', 'fn color_stretch('),
        item('mesh', 'pub(super) fn mesh_edges('),
        src['bending.rs'][src['bending.rs'].index('#[derive(Clone, Copy)]'):src['bending.rs'].index('#[cfg(test)]')],
        '''struct Config { stretch_compliance: f32, bend_compliance: f32 }
        fn main() -> Result<(), String> {
            let config = Config { stretch_compliance: 0.001, bend_compliance: 5000.0 };
            let input = std::io::read_to_string(std::io::stdin()).unwrap();
            let mut it = input.split_whitespace();
            let particles: Vec<_> = (0..1113).map(|_| Particle {
                position: std::array::from_fn(|_| it.next().unwrap().parse().unwrap()), inv_mass: 0.0
            }).collect();
            let particles = particles.as_slice();
            let indices: Vec<u32> = it.map(|i| i.parse().unwrap()).collect();
            let indices = indices.as_slice();''', stretch,
        '''let (stretch, stretch_colors) = color_stretch(particles.len(), stretch_constraints)?;
           let (bend, bend_colors) = color_bending(particles.len(), bend_constraints)?;
           for range in stretch_colors {
               println!("S {} {}", range.start, range.count);
           }
           for range in bend_colors {
               println!("B {} {}", range.start, range.count);
           }
           for row in stretch { println!("{:?}", row.particles); }
           for row in bend { println!("{:?}", row.particles); }
           Ok(())
        }''',
    ])
    # Keep pub(super) visibility intact by putting the excerpt inside a module.
    code = 'mod production {\n' + code.replace('fn main()', 'pub fn run()') + '\n}\nfn main(){ production::run().unwrap(); }'
    libs = sorted(deps.glob('libglam-*.rlib'))
    if not libs:
        raise FileNotFoundError(f'build the locked demo first: missing glam rlib under {deps}')
    lib = libs[0]
    report['rust'] = dict(version=subprocess.check_output(['rustc', '--version'], text=True, timeout=10).strip(),
                          glam=lib.name, glam_sha256=digest(lib.read_bytes()), excerpt_sha256=digest(code.encode()))
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'probe'
        compile_result = subprocess.run(['rustc', '--edition=2024', '-Adead_code', '-L', f'dependency={deps}',
                                         '--extern', f'glam={lib}', '-', '-o', binary],
                                        text=True, input=code, capture_output=True, timeout=45)
        require(not compile_result.returncode, compile_result.stderr)
        data = ' '.join(str(x) for rows in (binding.rest_m, binding.particle_triangles) for row in rows for x in row)
        run = subprocess.run([binary], input=data, capture_output=True, text=True, timeout=10)
        require(not run.returncode, run.stderr)
    report['production_order_sha256'] = digest(run.stdout.encode())
    return run.stdout.splitlines()


@dataclass(frozen=True)
class Color:
    kind: str
    number: int
    start: int
    rows: tuple

    @property
    def label(self):
        return f'{self.kind}{self.number}'

    def groups(self, width=WIDTH):
        return (len(self.rows) + width - 1) // width


def topology(binding, raw):
    """Independent exact check of ranges AND every oriented tuple, not just color counts."""
    faces = defaultdict(list)
    for a, b, c in binding.particle_triangles:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            faces[min(x, y), max(x, y)].append((z, x, y))
    edges = sorted(faces)
    hinges = []
    for edge in edges:
        if len(faces[edge]) == 1:
            continue
        (p, x, y), (q, u, v) = faces[edge]
        require((x, y) == (v, u) and p != q, f'bad hinge {edge}')
        hinges.append((p, q, x, y))
    require((len(edges), len(hinges)) == (3235, 3131), 'not R4 constraints')
    colors = []
    ranges, rows = iter(raw[:31]), iter(raw[31:])
    for kind, constraints, count in [('S', edges, 10), ('B', hinges, 21)]:
        used = defaultdict(int)
        buckets = defaultdict(list)
        for ids in constraints:
            mask = 0
            for p in ids:
                mask |= used[p]
            bit = (mask + 1) & ~mask
            for p in ids:
                used[p] |= bit
            buckets[bit.bit_length() - 1].append(ids)
        require(len(buckets) == count, f'{kind}: expected {count} colors')
        start = 0
        for i in range(count):
            expected = buckets[i]
            header = next(ranges)
            require(header == f'{kind} {start} {len(expected)}', f'{kind}{i}: bad range {header}')
            actual = tuple(tuple(json.loads(next(rows))) for _ in expected)
            for j, (got, wanted) in enumerate(zip(actual, expected, strict=True)):
                require(got == wanted, f'{kind}{i} slot {start+j}: {got} != {wanted}')
            colors.append(Color(kind, i, start, actual))
            start += len(actual)
    require(next(rows, None) is None, 'extra production constraints')
    return colors


def dependencies(colors, pins, report):
    # Consecutive uses of a free particle are sufficient edges for the GS partial order.
    # Ignore pins even for the lower bound; the actual validation includes them.
    touches = [set(p for row in c.rows for p in row) for c in colors]
    stats = []
    for i, c in enumerate(colors):
        require(len(touches[i]) == sum(map(len, c.rows)), f'{c.label} intra-color conflict')
        shared = touches[i] & touches[(i + 1) % len(colors)] - pins
        require(shared, f'{c.label}: no free dependency to next color')
        stats.append(dict(color=c.label, start=c.start, count=len(c.rows), groups=c.groups(),
                          idle=c.groups()*WIDTH-len(c.rows), fixed_only=sum(pins.issuperset(row) for row in c.rows),
                          free_shared_with_next=len(shared), example=min(shared)))
    report['colors'] = stats
    report['worst_tail'] = max(stats, key=lambda row: row['idle'])
    report['per_sweep'] = {}
    for name, selection in [('stretch', stats[:10]), ('bend', stats[10:]), ('total', stats),
                            ('single_group', [r for r in stats if r['groups'] == 1])]:
        totals = {k: sum(r[k] for r in selection) for k in ('count', 'groups', 'idle', 'fixed_only')}
        slots = totals['groups'] * WIDTH
        report['per_sweep'][name] = dict(colors=len(selection), **totals, slots=slots,
                                         idle_percent=round(100*totals['idle']/slots, 3))
    require(report['per_sweep']['total']['groups'] == 116, 'unexpected R4 workgroup count')
    last = {}
    predecessor, depth = {}, {}
    for stage, c in enumerate(colors * ROUNDS):
        for offset, ids in enumerate(c.rows):
            key = (stage, c.label, c.start + offset)
            parent = max(((depth[last[p]], last[p], p) for p in ids if p in last), default=(0, None, None))
            depth[key], predecessor[key] = parent[0]+1, parent[1:]
            for p in ids:
                if p not in pins:
                    last[p] = key
    chain = []
    node = max(depth, key=depth.get)
    while node:
        prev, particle = predecessor[node]
        chain.append(dict(stage=node[0], color=node[1], slot=node[2], via_particle=particle))
        node = prev
    report['free_critical_path'] = chain[::-1]
    require(len(chain) == len(colors)*ROUNDS, f'unexpected critical path {len(chain)}')


@dataclass(frozen=True)
class Dispatch:
    stages: tuple
    width: int = WIDTH
    groups: int = 1
    barrier: str = 'storage'


def plans(colors):
    base = [Dispatch((c,), groups=c.groups()) for c in colors]
    yield 'production', base * ROUNDS
    for width in (64, 128, 256):
        # Fuse only maximal same-kind runs which fit one group at the trial width.
        tail = []
        for d in base:
            c, = d.stages
            if len(c.rows) > width:
                tail.append(d)
            elif tail and tail[-1].width == width and tail[-1].groups == 1 and tail[-1].stages[0].kind == c.kind:
                tail[-1] = Dispatch(tail[-1].stages + (c,), width)
            else:
                tail.append(Dispatch((c,), width))
        yield f'tail{width}', tail * ROUNDS
        yield f'sweep{width}', [Dispatch(tuple(colors), width)] * ROUNDS
    yield 'four_sweeps64', [Dispatch(tuple(colors * ROUNDS))]


def validate(colors, plan):
    """Model striped workgroup traversal. Check particle histories and reordered lambda identity."""
    history = defaultdict(list)
    for c in colors * ROUNDS:
        for j, ids in enumerate(c.rows, c.start):
            for p in ids:
                history[p].append((c.kind, j))
    cursor = defaultdict(int)
    lambdas = defaultdict(int)
    slots = passes = 0
    for di, d in enumerate(plan):
        last = {}
        for phase, c in enumerate(d.stages):
            # Striped traversal may visit a later slot first. Diagnose an invalid
            # phase before comparing its (already undefined) serial history.
            seen = set()
            for row in c.rows:
                shared = seen.intersection(row)
                if shared:
                    raise ValueError(f'same phase: dispatch {di} phase {phase} particle {min(shared)}')
                seen.update(row)
            stride = d.width * d.groups
            waves = c.groups(stride)
            slots += waves * stride
            passes += waves
            for tid in range(stride):
                group = tid // d.width
                for j in range(tid, len(c.rows), stride):
                    key = (c.kind, c.start + j)
                    lambdas[key] += 1
                    for p in c.rows[j]:
                        if p in last:
                            prev_phase, prev_group = last[p]
                            why = f'dispatch {di} phase {prev_phase}->{phase} particle {p}'
                            require(prev_phase != phase, f'same phase: {why}')
                            require(prev_group == group, f'cross group: {why}')
                            require(d.barrier == 'storage', f'storage visibility: {why}')
                        last[p] = phase, group
                        i = cursor[p]
                        expected = history[p][i] if i < len(history[p]) else None
                        require(key == expected, f'order particle {p} visit {i}: {key} != {expected}')
                        cursor[p] += 1
    for p, seq in history.items():
        require(cursor[p] == len(seq), f'missing particle {p} visit {cursor[p]} of {len(seq)}')
    require(len(lambdas) == 6366 and set(lambdas.values()) == {ROUNDS}, 'lambda slot count')
    return dict(dispatches=len(plan), workgroups=sum(d.groups for d in plan),
                storage_barriers=sum(len(d.stages)-1 for d in plan), serial_lane_passes=passes,
                logical_slots=slots, idle=slots-6366*ROUNDS, particle_visits=sum(cursor.values()))


def controls(colors, cases):
    tail = cases['tail64']
    i = next(i for i, d in enumerate(tail) if len(d.stages) > 1)
    first = tail[i]
    a, b = first.stages[:2]
    changes = {
        'no_barrier': (replace(first, barrier='none'), 'storage visibility'),
        'wrong_barrier': (replace(first, barrier='workgroup'), 'storage visibility'),
        'flatten': (Dispatch((replace(a, rows=a.rows+b.rows),)), 'same phase'),
        'swap': (replace(first, stages=(b, a)), 'order particle'),
        'wrong_lambda': (replace(first, stages=(replace(a, start=a.start+1),)), 'order particle'),
    }
    invalid = [(label, tail[:i]+[d]+tail[i+1:], reason) for label, (d, reason) in changes.items()]
    invalid += [('cross_workgroup', [replace(cases['four_sweeps64'][0], groups=2)], 'cross group'),
                ('drop_last', tail[:-1], 'missing particle')]
    caught = {}
    for name, plan, reason in invalid:
        try:
            validate(colors, plan)
        except ValueError as exc:
            require(str(exc).startswith(reason), f'{name}: wrong diagnostic {exc}')
            caught[name] = str(exc)
        else:
            raise ValueError(f'accepted {name}')
    return caught


def probe(report, deps):
    src = sources(report)
    blob = (p0.ASSETS / p0.BODY).read_bytes()
    report['asset_sha256'] = digest(blob)
    require(report['asset_sha256'] == p0.EXPECTED[p0.BODY], 'wrong P0 body')
    mesh = c1.read_skirt(blob)
    binding = c1.build_map(mesh)
    c1.verify(mesh, binding)
    pins = {i for i in (*binding.waist, *binding.hem) if binding.rest_m[i][1] > 1.35}
    n = len(binding.rest_m)
    require((n, len(binding.particle_triangles), len(pins)) == (1113, 2122, 42), 'wrong R4 weld')
    colors = topology(binding, rust_probe(src, deps, binding, report))
    dependencies(colors, pins, report)
    cases = dict(plans(colors))
    report['rejected'] = controls(colors, cases)
    report['per_substep'] = {}
    for name, plan in cases.items():
        metrics = validate(colors, plan)
        metrics['dispatches_per_tick'] = STEPS * metrics['dispatches']
        metrics['fused'] = [dict(first=d.stages[0].label, last=d.stages[-1].label, stages=len(d.stages),
                                 constraints=sum(len(c.rows) for c in d.stages),
                                 original_peak_groups=max(c.groups() for c in d.stages))
                            for d in dict.fromkeys(plan) if len(d.stages) > 1]
        report['per_substep'][name] = metrics
    report['storage_bytes'] = dict(reference_limit=16384, particle_array=n*16, vec3_array=n*16,
                                   xyz_scalar_array=n*12, lambdas=6366*4, packed_range_pairs=len(colors)*8)
    report['status'] = 'PASS'


def summary(r):
    yield f"R5a {r['status']} | topology only, 0 GPU ticks; no timing or numeric equivalence"
    if 'error' in r:
        yield r['error']
        return
    yield 'per sweep: color start count groups64 idle fixed_only shared_free_to_next example_particle'
    for row in r['colors']:
        yield ' '.join(map(str, row.values()))
    for name, t in r['per_sweep'].items():
        yield (f"{name}: {t['colors']} colors, {t['count']} constraints, {t['groups']} groups; "
               f"idle {t['idle']}/{t['slots']} ({t['idle_percent']}%), fixed only {t['fixed_only']}")
    yield f"free chain/substep: {len(r['free_critical_path'])}; rejected: {', '.join(r['rejected'])}"
    yield 'per substep: plan dispatch groups storageBarriers serialLanePasses slots idle | dispatch/tick'
    for name, m in r['per_substep'].items():
        yield (f"{name} {m['dispatches']} {m['workgroups']} {m['storage_barriers']} {m['serial_lane_passes']} "
               f"{m['logical_slots']} {m['idle']} | {m['dispatches_per_tick']}")
    yield f"bytes: {r['storage_bytes']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deps', type=Path, default=Path(os.getenv('CARGO_TARGET_DIR', 'target')) / 'debug/deps')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(experiment='R5a', status='FAIL', command=sys.orig_argv, revision=p0.revision(),
                  backend='offline rustc + Python', python=sys.version.split()[0], ticks=0, device=None,
                  asset=p0.BODY, node=c1.SKIRT, substeps=STEPS, rounds=ROUNDS, width=WIDTH,
                  scope='R4 internal GS only, static topology; one modeled substep repeated 24x, no simulation',
                  criteria='exact R4 counts, production tuples/ranges, conflict-free, exact per-particle slot histories, '
                           'storage synchronization within one group, 124-stage free path, negative controls rejected')
    try:
        probe(report, args.deps.resolve())
    except Exception as exc:
        if isinstance(exc, (OSError, subprocess.TimeoutExpired)):
            report['status'] = 'BLOCKED'
        report['error'] = f'{type(exc).__name__}: {exc}'
    text = '\n'.join(summary(report)) + '\n'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.output / 'summary.txt').write_text(text)
    print(text, end='')
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
