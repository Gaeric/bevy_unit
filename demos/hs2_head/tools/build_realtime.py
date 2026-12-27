"""Bake a single static hair mesh, two mip chains and a transfer table."""

import argparse
import struct

import numpy as np
from scipy.ndimage import gaussian_filter

from check_groom import ASSETS, geometry, read_curves
import realtime_bangs
import realtime_cap
import realtime_contact
import realtime_locks


def quantize(x):
    return np.clip(np.rint(x), 0, 255).astype("u1")


def detail():
    """Periodic pigment and lateral tilt variations at strand scale."""
    rng = np.random.default_rng(87191)
    def field(sy, sx):
        a = gaussian_filter(rng.normal(size=(256, 512)), (sy, sx), mode="wrap")
        return a / a.std()

    grain = .69 * field(43, .44) + .31 * field(16, .36) + .31 * field(58, 1.4)
    slope = np.roll(grain, -1, axis=1) - np.roll(grain, 1, axis=1)
    return quantize(128 + np.dstack((64 * grain, 48 * slope + 18 * field(30, .58))))


def transfer():
    """Approximate integrated light through a bundle as a function of N.L and depth."""
    u = (np.arange(64) + .5) / 64
    nl, depth = np.meshgrid(2 * u - 1, u)
    # Front-facing fibers receive light near the surface. Backlighting crosses
    # the bundle. The second channel integrates two or more forward events.
    tau = depth * ((1 - nl) ** 2 * 1.38 + .22)
    ballistic = np.exp(-tau)
    a = .48
    multiple = np.exp(-tau * (1 - a)) - ballistic * (1 + a * tau)
    return quantize(np.dstack((ballistic, 6 * multiple)) * 255)


def mips(tex, levels):
    data = bytearray(tex.tobytes())
    for _ in range(1, levels):
        h, w, channels = tex.shape
        samples = tex.astype(float).reshape(h // 2, 2, w // 2, 2, channels)
        if channels == 4:
            samples[..., :3] *= samples[..., 3:]
        mean = samples.mean(axis=(1, 3))
        if channels == 4:
            mean[..., :3] /= np.maximum(mean[..., 3:], 1e-8)
            mean[mean[..., 3] == 0, :3] = (128, 128, 0)
        tex = quantize(mean)
        data.extend(tex.tobytes())
    return data


def tie():
    mesh = geometry(ASSETS / "hs2_body_greybox_mini_2.glb")["hair_.003"]
    n = np.asarray(mesh.vertex_normals)
    t = np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    # Negative gain identifies the fabric tie. Its atlas coordinates are constant.
    attrib = np.tile([.5, .5, 0., 0., -1.], (len(n), 1))
    vertices = np.hstack((mesh.vertices, n, t, attrib))
    return vertices, mesh.faces, np.full((128, 256, 4), [128, 128, 255, 255], "u1")


def build():
    curves = read_curves(ASSETS / "hs2_groom.bin")
    atlas = np.zeros((1024, 1024, 4), dtype="u1")
    vertices, indices = [], []
    for name, x, y, part in [
        ("cap", 0, 0, realtime_cap.build(curves["cap"])),
        ("bangs", 0, 512, realtime_bangs.build(curves["bangs"])),
        ("tail", 512, 512, realtime_locks.tail(curves["tail"])),
        ("curls", 768, 512, realtime_locks.curls(curves["curls"])),
        ("tie", 768, 896, tie()),
    ]:
        v, f, tex = part
        h, w, _ = tex.shape
        assert tex.dtype == np.uint8 and v.shape[1] == 14 and f.shape[1] == 3
        assert np.isfinite(v).all() and 0 <= f.min() and f.max() < len(v)
        assert np.all((v[:, 9:11] >= 0) & (v[:, 9:11] <= 1))
        assert np.allclose(np.linalg.norm(v[:, 3:6], axis=1), 1, atol=.001)
        assert np.allclose(np.linalg.norm(v[:, 6:9], axis=1), 1, atol=.001)
        a, b, c = v[f, :3].transpose(1, 0, 2)
        assert np.min(np.linalg.norm(np.cross(b-a, c-a), axis=1)) > 1e-12
        # Leave a four-pixel gutter around periodic lock seams. The cap spans
        # the full width and needs no horizontal padding.
        pad = 4 if name in ("tail", "curls") else 0
        if pad:
            cols = np.rint(np.linspace(0, w - 1, w - 2 * pad)).astype(int)
            tex = np.pad(tex[:, cols], ((0, 0), (pad, pad), (0, 0)), mode="edge")
        atlas[y:y+h, x:x+w] = tex
        v[:, 9:11] = ([x + pad + .5, y + .5] + v[:, 9:11] * [w - 2 * pad - 1, h - 1]) / 1024
        indices.append(f + sum(map(len, vertices)))
        vertices.append(v)
        print(f"{name:6} {len(v):5} vertices {len(f):5} triangles {w:4} x {h:3}")
    v, f = np.vstack(vertices), np.vstack(indices)
    data = mips(atlas, 6) + mips(detail(), 9) + transfer().tobytes()
    data += realtime_contact.bake(v, f).tobytes()
    # The signed gain travels in the fourth component of the tangent.
    budget = 56 * len(v) + 6 * len(f) + len(data)
    assert len(v) < 65536 and len(f) <= 27331 and budget <= 8 * 1024**2
    print(f"Mesh: {len(v)} vertices {len(f)} triangles. Textures: {len(data)} bytes. "
          f"Total GPU payload: {budget} bytes ({budget/1024**2:.3f} MiB)")
    return (struct.pack("<8sII", b"HS2R0001", len(v), len(f))
            + v.astype("<f4").tobytes() + f.astype("<u2").tobytes() + data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ASSETS / "hs2_realtime.bin"
    data = build()
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("Rebuild hs2_realtime.bin")
        print("PASS: identical to shipped asset")
    else:
        path.write_bytes(data)
        print(f"Wrote {path} ({len(data)} bytes)")
