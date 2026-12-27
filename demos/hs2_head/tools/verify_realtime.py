"""Capture the realtime hair comparisons, or inspect existing frames and timings."""

import argparse
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from verify_groom import MATRIX, validate
from verify_portraits import DEMO


STAGES = ("eyes", "groom", "realtime")
BOXES = {
    "portrait": (330, 110, 740, 446),
    "profile": (441, 207, 835, 450),
    "curl": (279, 240, 464, 779),
    "crown": (405, 114, 841, 339),
    "rim": (202, 210, 330, 523),
    "bench": (180, 60, 450, 245),
}


def rows():
    for name, (w, h, n, _) in MATRIX.items():
        for stage in STAGES[1:] if name == "rim" else STAGES:
            yield name, stage, w, h, n, f"frames/{name}-{stage}"
    for stage in STAGES:
        yield "bench", stage, 640, 720, 1, f"bench/{stage}"


def capture(binary, path, view, stage, w, h, n, count):
    camera = "curl" if view == "rim" else "portrait" if view == "bench" else view
    args = [str(binary), "--view", camera, "--stage", stage, "--width", str(w),
            "--height", str(h), "--samples", str(n), "--output", str(path)]
    if view == "rim":
        args.append("--backlight")
    if view == "bench":
        args += ["--bench-frames", str(count)]
    path.parent.mkdir(parents=True, exist_ok=True)
    print(" ".join(args), flush=True)
    with path.with_suffix(".log").open("w") as log:
        subprocess.run(args, cwd=DEMO, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "NO_COLOR": "1", "RUST_LOG": "warn,hs2_head=info"})


def timing(path, count):
    log = path.with_suffix(".log").read_text()
    warm, separator, _ = log.partition("Requesting sample")
    records = re.findall(r"Bench frame (\d+)/(\d+) wall_ms=([\d.]+)", warm)
    if not separator or [(int(i), int(n)) for i, n, _ in records] != [(i+1, count) for i in range(count)]:
        raise ValueError(f"{path}: incomplete benchmark")
    ms = np.array([float(t) for _, _, t in records])
    if not np.all(np.isfinite(ms) & (ms > 0)):
        raise ValueError(f"{path}: invalid timings")
    print(f"{path.stem:9} {count} synchronized frames, median {np.median(ms):.2f} ms, "
          f"range {ms.min():.2f} to {ms.max():.2f} ms")
    return np.median(ms)


def inspect(view, images):
    x, y, right, bottom = BOXES[view]
    current = images["realtime"]
    for stage, ref in images.items():
        if stage == "realtime":
            continue
        a = ref[y:bottom, x:right]
        b = current[y:bottom, x:right]
        diff = np.abs(b - a).mean()
        print(f"{view:9} {stage:5} -> realtime, region {BOXES[view]} mean |RGB change| {diff:.2f}/255")
        if diff < 1.0:
            raise ValueError(f"{view}: no visible hair change")
        if view in ("profile", "portrait", "bench"):
            bg = np.abs(current[10:80, 10:85] - ref[10:80, 10:85]).mean()
            if bg > .5:
                raise ValueError(f"{view}: unexpected background change")
    if view == "crown":
        for stage, im in images.items():
            a = im[:275, 492:730]
            mask = a[..., 0] > a[..., 2] + 2
            if not mask.any(axis=0).all():
                raise ValueError(f"{stage}: incomplete crown")
            print(f"{stage:9} median crown y {np.median(mask.argmax(axis=0)):.1f} px")


def check(output, binary, count):
    images, times = {}, {}
    for view, stage, w, h, n, name in rows():
        path = output / (name + ".png")
        if binary:
            capture(binary, path, view, stage, w, h, n, count)
        images[stage] = validate(path, stage, w, h, n)
        if view == "bench":
            times[stage] = timing(path, count)
        if stage == "realtime":
            inspect(view, images)
            images.clear()
    for ref in ("eyes", "groom"):
        print(f"{ref} -> realtime, median wall time change {times['realtime']/times[ref]-1:+.1%}")
    print("PASS: 17 PNGs, per-sample readbacks, bake counts, benchmark sequence and image checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--binary", type=Path)
    source.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, default=DEMO / "output" / "realtime")
    parser.add_argument("--bench-frames", type=int, default=12)
    options = parser.parse_args()
    check(options.output.resolve(), options.binary.resolve() if options.binary else None, options.bench_frames)
