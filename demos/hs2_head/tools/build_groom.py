"""Regenerate the static HS2 centerlines. One unit in the file is 10 micrometres."""
import argparse
from pathlib import Path
import struct

import numpy as np

import cap_guides
import curl_guides
import fringe_guides


ASSETS = Path(__file__).resolve().parents[3] / 'assets' / 'materials'


def build(model: Path) -> bytes:
    out = bytearray(b'HS2G0001')
    groups = (cap_guides.build(model), *fringe_guides.build(model), curl_guides.build(model))
    for name, lines in zip(('cap', 'bangs', 'tail', 'curls'), groups, strict=True):
        n, samples, coords = lines.shape
        packed = np.rint((lines - [0, 18, 0]) * 10000)
        if coords != 3 or not np.all(np.abs(packed) <= 32767):
            raise ValueError(f'{name}: invalid coordinates')
        lengths = np.linalg.norm(np.diff(packed, axis=1), axis=-1) / 100
        if lengths.min() == 0 or len(np.unique(packed.reshape(n, -1), axis=0)) != n:
            raise ValueError(f'{name}: duplicate curves or coincident vertices')
        print(f'{name:6s} {n:5} x {samples}, median {np.median(lengths.sum(axis=1)):.2f} mm, '
              f'bounds {lines.min(axis=(0,1))} to {lines.max(axis=(0,1))}')
        out.extend(struct.pack('<II', n, samples))
        out.extend(packed.astype('<i2').tobytes())
    return bytes(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing the binary")
    args = parser.parse_args()
    data = build(ASSETS / 'hs2_body_greybox_mini_2.glb')
    path = ASSETS / 'hs2_groom.bin'
    if args.check:
        if data != path.read_bytes():
            raise ValueError(f"Rebuilt centerlines differ from {path}")
        print(f"PASS: {len(data)} bytes reproduced")
    else:
        path.write_bytes(data)
