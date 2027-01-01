"""H3c: independently check all three HS2R0001 fringe panels on a live turn."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_assets import accessor, glb, require, transform
from verify_curls import angle, digest, norm, prepare_surfaces, unit
from verify_physics import ASSETS, BODY, EXPECTED, HAIR, ROOT, TOOLS, revision

GROUPS = [(0, 73, 6), (2188, 14, 12), (2808, 14, 12)]


def contacts(rows):
    keys = [(t, g, z, p) for t in range(121) for g in range(3) for z in range(5)
            for p in ('head', 'ear', 'curls')]
    require(len(keys) == len(rows), 'missing surface samples')
    nearest = {}
    for key, r in zip(keys, rows):
        t, g, z, part = key
        require((int(r['tick']), int(r['group']), int(r['zone']), r['part']) == key, 'wrong sample')
        hits, gap = int(r['contacts']), float(r['gap_m'])
        expected = (157, 26, 28)[g] if z == 0 and part == 'head' else 0
        require(hits == expected and np.isfinite(gap) and gap >= 0 and
                (gap <= 1e-9) == bool(hits), f'changed contact: {r}')
        if z:
            name = f'{part}{g}'
            if name not in nearest or gap < float(nearest[name]['gap_m']):
                nearest[name] = r
    return nearest


def smooth_reference(points_mm, group):
    # Independently integrate a forced, damped angle as a second-order difference
    # equation. Input acceleration is the second difference of the cubic yaw.
    s = np.clip(np.arange(481)/240 - .5, 0, .5)
    yaw = np.deg2rad(720*s**2 - 960*s**3)
    freq = (68, 44, 44)[group]
    decay = np.exp(-.86*freq/240)
    theta = np.zeros(481)
    for i, impulse in enumerate(np.diff(yaw, 2, prepend=0.), 1):
        theta[i] = ((1+decay*(1-(freq/240)**2))*theta[i-1]
                    - decay*(theta[i-2]+impulse))
    top, span = (1966, 80) if group == 0 else (1920, 90)
    t = np.clip((top-points_mm[:, 1])/span, 0, 1)
    phi = theta[::4, None]*(3*t*t-2*t**3)
    x, y, z = points_mm.T
    return np.stack([np.cos(phi)*x+np.sin(phi)*z, np.broadcast_to(y, phi.shape),
                     np.cos(phi)*z-np.sin(phi)*x], axis=-1)


def inspect(data, *, smooth=False):
    require(data.shape == (121, 3428, 9) and np.isfinite(data).all(), 'bad data')
    asset = np.fromfile(ASSETS/HAIR, '<f4', offset=16, count=15589*14).reshape(-1, 14)
    require((data[:31] == asset[5625:9053, :9]).all(), 'rest mismatch')
    p, n, tangent = np.split(data.astype(float), 3, -1)
    p *= 100
    for v in (n, tangent):
        require(abs(norm(v)-1).max() < 1e-5 and angle(v[:-1], v[1:]).max() < 10, 'bad frame')
    groups = []
    for base, width, inset in GROUPS:
        last = base + (22+inset)*width
        outer = p[:, base:base+22*width].reshape(121, 22, width, 3)
        inner = p[:, base+22*width:last].reshape(121, inset, width, 3)
        ribbons = p[:, last:last+144].reshape(121, 8, 9, 2, 3)
        require((outer[:, :11] == outer[0, :11]).all(), 'moved roots')
        anchors = ribbons[:, :, 0].mean(2)
        distance = norm(anchors[:, :, None]-outer[:, None, 13])
        columns = distance[0].argmin(-1)
        gap = norm(anchors-outer[:, 13, columns])
        require(abs(gap-.4).max() < .04, 'detached ribbon')
        thickness = norm(inner-outer[:, -inset:])
        thickness_error = float(abs(thickness/thickness[0]-1).max())
        lengths = norm(np.diff(outer, axis=1))
        strain = float(abs(lengths/lengths[0]-1).max())
        require(max(thickness_error, strain) < .05, 'excess deformation')
        tips = outer[:, -1].mean(1)
        lateral = (tips-tips[0]) @ unit(np.cross([0, 1, 0], tips[0]))
        lag, swing, second = -lateral[31:61].min(), lateral[61:].max(), -lateral[61:].min()
        if smooth:
            panel = p[:, base:last+144]
            expected = smooth_reference(panel[0], len(groups))
            residual = float(norm(panel-expected).max())
            require(residual < .0003 and min(lag, swing) > 0 and abs(lateral[-30:]).max() < .05,
                    f'smooth response mismatch {len(groups)}: {residual} mm')
        else:
            require(min(lag, swing) > .5 and abs(lateral[-30:]).max() < .05, 'frozen or unsettled')
        groups.append(dict(lag_mm=float(lag), swing_mm=float(swing), reverse_mm=float(second),
                           strain=strain, thickness_error=thickness_error, anchors=columns.tolist(),
                           worst_anchor_mm=float(abs(gap-.4).max())))
        if smooth:
            groups[-1]['reference_error_mm'] = residual
    return groups


def visibility_loss(point, rays, faces):
    # Two-sided nearest-hit distance in mm. Same 45 mm support and smooth
    # falloff as realtime_contact.bake, but sampled on the actual head vertices.
    a, b, c = faces.transpose(1, 0, 2)
    u, v = b-a, c-a
    normal = np.cross(u, v)
    r = a-point
    det = np.einsum('ik,jk->ij', rays, normal)
    denom = np.where(abs(det) > 1e-12, det, 1.)
    t = (r*normal).sum(-1)/denom
    s = np.einsum('ik,jk->ij', rays, np.cross(v, r))/denom
    q = np.einsum('ik,jk->ij', rays, np.cross(r, u))/denom
    ok = (abs(det) > 1e-12) & (s >= 0) & (q >= 0) & (s+q <= 1) & (t > 0)
    d = np.where(ok, t, 45.).min(axis=1, initial=45.)/45.
    return float(((1-d)**2 * (1+2*d)).mean())


def ray_probe(out, point, normals, ids, strength):
    indices = np.fromfile(ASSETS/HAIR, '<u2', count=23856*3, offset=16+15589*56).reshape(-1, 3)
    rows = []
    for tick in [31, 32, 61, 62]:
        points = np.fromfile(out/f'hair-{tick}.f32', '<f4').reshape(15589, 3).astype(float)*100
        rest = np.fromfile(out/'hair-0.f32', '<f4').reshape(15589, 3).astype(float)*100
        control = points.copy()
        control[5625:9053] = rest[5625:9053]
        dynamic, rigid = points[indices], control[indices]
        lo = np.minimum(dynamic.min(1), rigid.min(1))
        hi = np.maximum(dynamic.max(1), rigid.max(1))
        for i in ids:
            n = normals[i]
            origin = point[i]+.02*n
            nearby = norm(np.maximum(0, np.maximum(lo-origin, origin-hi))) <= 45
            side = unit(np.cross(n, [1, 0, 0] if abs(n[1]) > .95 else [0, 1, 0]))
            k = np.arange(96)[:, None]
            theta = k*np.pi*(3-np.sqrt(5))
            r2 = (k+.5)/96
            rays = np.sqrt(1-r2)*n + np.sqrt(r2)*(np.cos(theta)*side + np.sin(theta)*np.cross(n, side))
            a, b = [visibility_loss(origin, rays, f[nearby]) for f in (rigid, dynamic)]
            rows.append(dict(tick=tick, vertex=int(i), baked=float(strength[i]), control=a, dynamic=b, drop=a-b))
    with (out/'occlusion.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=['tick', 'vertex', 'baked', 'control', 'dynamic', 'drop'])
        writer.writeheader()
        writer.writerows(rows)
    return max(rows, key=lambda r: r['drop'], default=None)


def occlusion(data, out):
    # Diagnostic only: find head vertices near hair that moves away. The baked
    # map integrates many directions and occluders; distance is not an AO estimate.
    doc, buf = glb((ASSETS/BODY).read_bytes())
    node, = [n for n in doc['nodes'] if n.get('name') == 'o_body_cf']
    primitive, = [p for p in doc['meshes'][node['mesh']]['primitives']
                  if doc['materials'][p['material']]['name'] == 'Head_']
    attrs = primitive['attributes']
    points = np.array([transform(node, v) for v in accessor(doc, buf, attrs['POSITION'], 'VEC3')])*1000
    uv = np.array(accessor(doc, buf, attrs['TEXCOORD_0'], 'VEC2'))
    tex = np.frombuffer((ASSETS/HAIR).read_bytes()[-512*512:], 'u1').reshape(512, 512)
    x, y = np.clip((uv*512).astype(int), 0, 511).T
    strength = tex[y, x].astype(float)/255
    ids = np.where((points[:, 2] > 25) & (points[:, 1] > 1820) & (points[:, 1] < 1966))[0]
    hair = data[[0, 31, 32, 61, 62], :, :3]*100
    def distances(i):
        return norm(points[i, None]-hair[:, None]).min(-1)
    dist = np.concatenate([distances(ids[i:i+32]) for i in range(0, len(ids), 32)], axis=1)
    detached = (dist[0] < 5) & (dist.max(0)-dist[0] > 1)
    require(np.ptp(node['scale']) < 1e-5, 'nonuniform normal transform')
    normals = unit(np.array([transform(node, v) for v in accessor(doc, buf, attrs['NORMAL'], 'VEC3')])
                   - transform(node, (0, 0, 0)))
    worst = ray_probe(out, points, normals, ids[detached], strength)
    return dict(status='MEASURED', worst_drop=worst, head_vertices=len(ids), near=int((dist[0] < 5).sum()),
                receding=int(detached.sum()), max_static_contact=float(strength[ids[detached]].max(initial=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = TOOLS.parent/'src/realtime/tail'
    report = dict(experiment='H3c', status='FAIL', revision=revision(), command=sys.orig_argv,
                  ticks=[0, 120], backend='CPU f64, f32 Mesh', hz=60, substeps=4)
    try:
        files = [ASSETS/BODY, ASSETS/HAIR, src/'fringe.rs', src/'dynamics.rs', src/'contact.rs',
                 src/'contact/fringe_probe.rs', src.with_suffix('.rs'), Path(__file__), TOOLS/'verify_curls.py']
        report['sha256'] = {p.name: digest(p) for p in files}
        require(all(report['sha256'][k] == EXPECTED[k] for k in (BODY, HAIR)), 'asset mismatch')
        prepare_surfaces(out, report)
        cmd = ['cargo', 'test', '--locked', '-j', '2', '-p', 'hs2_head', '--features', 'bevy_cloth',
               'measure_fringe', '--', '--ignored']
        report['probe_command'] = cmd
        with (out/'probe.log').open('x') as log:
            subprocess.run(cmd, check=True, cwd=ROOT, timeout=480, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, HS2_FRINGE_DIR=str(out)))
        require('measure_fringe ... ok' in (out/'probe.log').read_text(), 'probe missing')
        with (out/'hits.csv').open() as stream:
            report['nearest'] = contacts(list(csv.DictReader(stream)))
        data = np.fromfile(out/'fringe.f32', '<f4').reshape(-1, 3428, 9)
        report['groups'] = inspect(data)
        report['static_contact'] = occlusion(data, out)
        report.update(status='PASS', mesh_sha256=digest(out/'fringe.f32'))
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    (out/'report.json').write_text(text)
    (out/'summary.txt').write_text(text)
    print(text)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
