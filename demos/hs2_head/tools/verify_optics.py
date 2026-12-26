"""Render paired material stages and check the shipped model. Requires NumPy and Pillow."""

import argparse
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from verify_portraits import DEMO, RECIPES


# Each row is a controlled camera. Only --stage changes within a row.
MATRIX = {
    "portrait": (1080, 1280, 12, ["baseline", "skin", "hair", "eyes"]),
    "ear": (1040, 880, 8, ["baseline", "skin"]),
    "profile": (960, 960, 8, ["skin", "hair"]),
    "eyes": (1280, 640, 8, ["hair", "eyes"]),
    "oblique": (1152, 640, 8, ["hair", "eyes"]),
}


def load_frames(directory, command):
    frames = {}
    for view, (w, h, samples, stages) in MATRIX.items():
        for stage in stages:
            key = f"{view}-{stage}"
            if key == "ear-baseline":
                key = "ear-base"
            path = directory / f"{key}.png"
            log = path.with_suffix(".log")
            if command:
                args = [*command, "--view", view, "--stage", stage, "--samples", str(samples),
                        "--width", str(w), "--height", str(h), "--output", str(path)]
                if view == "ear":
                    args.append("--backlight")
                print(" ".join(args), flush=True)
                with log.open("w") as stream:
                    subprocess.run(args, cwd=DEMO, check=True, stdout=stream,
                                   stderr=subprocess.STDOUT,
                                   env={**os.environ, "RUST_LOG": "warn,hs2_head=info",
                                        "NO_COLOR": "1"})
            text = log.read_text()
            done = re.findall(r"(\w+) bake complete \(v0\)", text)
            if sorted(done) != sorted(RECIPES) or "Saved " not in text or " ERROR " in text:
                raise RuntimeError(f"{key}: bake or pipeline failure in {log}")
            sequence = re.findall(r"Requesting sample (\d+/\d+)", text)
            if sequence != [f"{i+1}/{samples}" for i in range(samples)]:
                raise RuntimeError(f"{key}: incomplete sample sequence")
            deviations = [float(x) for x in re.findall(r"Readback \d+ mean=[\d.]+ std=([\d.]+)", text)]
            if len(deviations) != samples or min(deviations) < 0.72 * np.median(deviations):
                raise ValueError(f"{key}: inconsistent frame contrast {deviations}")
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
                if im.size != (w, h) or np.std(im.convert("L")) < 12 or (rgb >= 255).mean() > 0.05:
                    raise ValueError(f"{key}: dimensions, blank capture or clipping")
            frames[view, stage] = rgb
            print(f"PASS {key} {w}x{h} 12 bakes {samples} samples")
    return frames


def compare(frames):
    # Measure change in the selected region, not a subjective quality score.
    def delta(view, a, b, box):
        x, y, right, bottom = box
        d = (frames[view, b] - frames[view, a])[y:bottom, x:right]
        print(f"{view} {a}->{b} {box} mean RGB {d.mean((0, 1)).round(3)} "
              f"MAE {np.abs(d).mean():.4f} / 255")
        return d

    ear = delta("ear", "baseline", "skin", (805, 305, 925, 480))
    cheek = delta("ear", "baseline", "skin", (501, 400, 627, 513))
    if ear[:, :, 0].mean() < 2.0 or ear[:, :, 0].mean() <= 2 * ear[:, :, 1].mean():
        raise ValueError("Expected red-dominant ear transmission")
    if np.abs(cheek).mean() > 2.0:
        raise ValueError("Check backlighting leakage into the cheek")
    for view, a, b, box in [
        ("portrait", "baseline", "skin", (345, 677, 660, 907)),
        ("portrait", "skin", "hair", (382, 188, 832, 477)),
        ("profile", "skin", "hair", (405, 174, 821, 341)),
        ("portrait", "hair", "eyes", (554, 584, 668, 637)),
        ("eyes", "hair", "eyes", (275, 255, 410, 353)),
        ("oblique", "hair", "eyes", (682, 260, 797, 356)),
    ]:
        change = delta(view, a, b, box)
        if np.abs(change).mean() < 0.08:
            raise ValueError(f"{view}: no visible material response")
    bg = delta("portrait", "baseline", "eyes", (0, 0, 150, 200))
    if np.abs(bg).mean() > 0.5:
        raise ValueError("Background changed, check framing and exposure")

    # Fixed scan bands are specific to this model and the 42-degree camera.
    # Stay below the glint and inside the limbus on both sides. This measures
    # apparent motion of the dark pupil, not physical motion of either mesh.
    for x0, x1 in [(248, 311), (696, 771)]:
        centers = []
        for stage in ("hair", "eyes"):
            green = frames["oblique", stage][299:310, x0:x1, 1]
            points = np.nonzero(green < 40)[1]
            if len(points) < 40:
                raise ValueError("Check pupil exposure or camera framing")
            centers.append(x0 + points.mean())
        shift = centers[1] - centers[0]
        print(f"oblique x={x0}..{x1-1}: pupil center {centers[0]:.2f} -> {centers[1]:.2f}, "
              f"shift {shift:.2f} px")
        if not 3.0 < shift < 20.0:
            raise ValueError("Unexpected parallax direction or magnitude")

    # The crown is warm relative to the blue backdrop. Estimate its projected
    # contour from a band of columns away from the moving ends of the bangs.
    for stage in ("skin", "hair"):
        upper = frames["portrait", stage][:200, 548:666]
        strands = (upper[:, :, 0] > upper[:, :, 1]) & (upper[:, :, 0] > 50)
        if not np.all(strands.any(axis=0)):
            raise ValueError("Unexpected crown silhouette")
        y = np.median(strands.argmax(axis=0))
        print(f"portrait {stage} crown y median {y:.1f} px")
        band = frames["profile", stage][174:341, 405:821]
        luma = band @ [0.2126, 0.7152, 0.0722]
        print(f"profile {stage} hair luma p50 / p99: {np.percentile(luma, [50, 99]).round(2)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path, default=DEMO / "output" / "optics")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    command = [str(args.binary.resolve())] if args.binary else ["cargo", "run", "-p", "hs2_head", "--"]
    compare(load_frames(directory, None if args.check_only else command))


if __name__ == "__main__":
    main()
