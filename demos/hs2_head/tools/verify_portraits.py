"""Headless regression check for the shipped GLB. Requires Pillow."""

import argparse
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageStat


DEMO = Path(__file__).resolve().parents[1]
RECIPES = {"head", "body", "eye", "eyeshadow", "eyelash", "hair"}
RECIPES.update(f"hair_{i:03}" for i in range(1, 7))
# Keep an unaligned width to exercise GPU row padding in the screenshot path.
VIEWS = {
    "portrait": (1080, 1280, 12),
    "front": (960, 1080, 8),
    "profile": (960, 960, 8),
    "eyes": (1280, 640, 8),
    "bust": (960, 1080, 8),
}


def check(view, directory, command):
    width, height, samples = VIEWS[view]
    image_path = directory / f"{view}.png"
    log_path = directory / f"{view}.log"
    args = [
        *command, "--stage", "baseline", "--view", view, "--width", str(width), "--height", str(height),
        "--samples", str(samples), "--output", str(image_path),
    ]
    print(" ".join(args), flush=True)
    with log_path.open("w") as log:
        result = subprocess.run(
            args, cwd=DEMO, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "RUST_LOG": "warn,hs2_head=info", "NO_COLOR": "1"},
        )
    text = log_path.read_text()
    done = re.findall(r"(\w+) bake complete \(v0\)", text)
    if result.returncode or sorted(done) != sorted(RECIPES) or "Saved " not in text:
        raise RuntimeError(f"{view}: expected all 12 initial bakes and a saved image. See {log_path}")
    with Image.open(image_path) as image:
        if image.size != (width, height):
            raise ValueError(f"{view}: wrong dimensions {image.size}")
        luma = image.convert("L")
        lo, hi = luma.getextrema()
        deviation = ImageStat.Stat(luma).stddev[0]
        # Detect blank captures and severe clipping, not artistic quality.
        if hi - lo < 80 or deviation < 12 or luma.histogram()[255] > width * height * 0.05:
            raise ValueError(f"{view}: suspect exposure or missing model in {image_path}")
        print(f"{view}: {len(done)} bakes, luminance {lo}..{hi}, stddev {deviation:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="Prebuilt executable with runtime libraries available")
    parser.add_argument("--output", type=Path, default=DEMO / "output" / "review")
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    command = [str(args.binary.resolve())] if args.binary else ["cargo", "run", "-p", "hs2_head", "--"]
    for view in args.views:
        check(view, directory, command)


if __name__ == "__main__":
    main()
