"""Render the HS2 groom comparisons or validate raw PNGs and readback logs."""
import argparse
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from verify_portraits import DEMO, RECIPES


# Use the same lens, exposure, lights, target and jitter sequence within a row.
MATRIX = {
    "crown": (1200, 752, 8, ("eyes", "groom")),
    "profile": (1024, 1024, 8, ("eyes", "strands", "deep", "groom")),
    "curl": (768, 1024, 8, ("eyes", "groom")),
    "portrait": (1080, 1280, 12, ("eyes", "groom")),
    "rim": (540, 720, 6, ("deep", "groom")),
}
VISIBLE = {"eye", "eyeshadow", "eyelash", "body", "head", "hair_003"}


def validate(path, stage, width, height, samples):
    log = path.with_suffix(".log").read_text()
    expected = RECIPES if stage == "eyes" else VISIBLE
    if stage == "realtime":
        expected = VISIBLE - {"hair_003"}
    baked = re.findall(r"(\w+) bake complete \(v0\)", log)
    if sorted(baked) != sorted(expected) or " ERROR " in log or "Saved " not in log:
        raise ValueError(f"{path}: missing bakes or pipeline failure")
    if stage == "realtime":
        if ("Realtime hair: 15589 vertices, 23856 triangles, 7227020 payload bytes" not in log
                or "extinction field" in log):
            raise ValueError(f"{path}: unexpected mesh or volume")
    elif stage != "eyes":
        grid = "[1, 1, 1]" if stage == "strands" else "[144, 304, 256]"
        expected = f"33168 strands, 932940 segments, {grid} extinction field, stage {stage.title()}"
        if expected not in log:
            raise ValueError(f"{path}: missing groom or unexpected stage")
    requests = re.findall(r"Requesting sample (\d+/\d+)", log)
    reads = re.findall(r"Readback (\d+) mean=([\d.]+) std=([\d.]+)", log)
    if requests != [f"{i+1}/{samples}" for i in range(samples)] or len(reads) != samples:
        raise ValueError(f"{path}: missing samples")
    std = np.array([float(r[2]) for r in reads])
    if [int(r[0]) for r in reads] != list(range(1, samples+1)) or std.min() < 0.7 * np.median(std):
        raise ValueError(f"{path}: inconsistent readbacks")
    with Image.open(path) as im:
        if im.size != (width, height) or im.mode != "RGB":
            raise ValueError(f"{path}: unexpected image format")
        rgb = np.asarray(im, dtype=np.float32)
    if rgb.std() < 10 or (rgb >= 255).mean() > 0.01:
        raise ValueError(f"{path}: nearly blank or clipped frame")
    return rgb


def frames(output, command):
    result = {}
    for view, (width, height, samples, stages) in MATRIX.items():
        for stage in stages:
            path = output / f"{view}-{stage}.png"
            if command:
                camera = ["curl", "--backlight"] if view == "rim" else [view]
                args = [*command, "--view", *camera, "--stage", stage, "--width", str(width),
                        "--height", str(height), "--samples", str(samples), "--output", str(path)]
                print(" ".join(args), flush=True)
                with path.with_suffix(".log").open("w") as stream:
                    subprocess.run(args, cwd=DEMO, check=True, stdout=stream, stderr=subprocess.STDOUT,
                                   env={**os.environ, "NO_COLOR": "1", "RUST_LOG": "warn,hs2_head=info"})
            result[view, stage] = validate(path, stage, width, height, samples)
    return result


def compare(images):
    def region(view, a, b, box):
        x0, y0, x1, y1 = box
        before, after = [images[view, stage][y0:y1, x0:x1] for stage in (a, b)]
        diff = after - before
        luma = np.array([.2126, .7152, .0722])
        means = [float((im @ luma).mean()) for im in (before, after)]
        mae = float(abs(diff).mean())
        print(f"{view} {a}->{b} {box} luma {means[0]:.2f} -> {means[1]:.2f}, "
              f"RGB MAE {mae:.3f} / 255")
        return means[1] - means[0], mae

    for view, box in [
        ("crown", (405, 114, 841, 339)), ("profile", (441, 207, 835, 450)),
        ("curl", (279, 240, 464, 779)), ("portrait", (330, 110, 740, 446)),
    ]:
        if region(view, "eyes", "groom", box)[1] < 2.0:
            raise ValueError(f"{view}: unchanged hair")
    # Isolate optical terms using exactly the same geometry and exposure.
    side = (441, 207, 835, 450)
    if region("profile", "eyes", "strands", side)[1] < 2:
        raise ValueError("Missing geometry change")
    if region("profile", "strands", "deep", side)[0] > -1:
        raise ValueError("No measurable hair attenuation")
    if region("profile", "deep", "groom", side)[0] < 0.1:
        raise ValueError("No measurable inter-fiber scattering")
    cheek = (451, 591, 522, 739)
    if region("profile", "strands", "deep", cheek)[0] > -1:
        raise ValueError("Missing cast shadow on cheek")
    if region("profile", "deep", "groom", cheek)[1] > 0.5:
        raise ValueError("Inter-fiber scattering changed the skin receiver")
    if region("rim", "deep", "groom", (202, 210, 330, 523))[0] <= 0.01:
        raise ValueError("Backlit curl did not respond to scattering")
    # Background and skin controls protect against exposure changes.
    for a, b in (("eyes", "groom"), ("strands", "deep"), ("deep", "groom")):
        if region("profile", a, b, (10, 10, 142, 137))[1] > 0.5:
            raise ValueError("Unexpected background change")
    if region("profile", "deep", "groom", (256, 615, 311, 726))[1] > 0.5:
        raise ValueError("Multiple scattering affected bare skin")

    # High vertical contrast includes hair detail as well as sheet seams.
    # Compare the tail of its distribution, without treating it as a score.
    for view, box in (("profile", side), ("curl", (309, 242, 389, 375))):
        x0, y0, x1, y1 = box
        for stage in ("eyes", "groom"):
            luma = images[view, stage][y0:y1, x0:x1] @ [.2126, .7152, .0722]
            p99 = np.percentile(abs(np.diff(luma, axis=0)), 99)
            print(f"{view} {stage} {box} vertical luma step p99 {p99:.2f}")

    # Warm fibers over the cold backdrop. Count distinct crossings of
    # the upper contour per column to characterize flyaways, not aesthetics.
    for stage in ("eyes", "groom"):
        area = images["crown", stage][:275, 492:730]
        mask = area[:, :, 0] > area[:, :, 2] + 2
        if not mask.any(axis=0).all():
            raise ValueError("Incomplete crown")
        crossings = np.count_nonzero(mask[1:] != mask[:-1], axis=0)
        print(f"crown {stage}: median top y {np.median(mask.argmax(axis=0)):.1f} px, "
              f"columns with flyaway gaps {(crossings > 1).mean():.1%}")
    print("PASS: 12 raw images, 8 controlled comparisons")


def check_receiver(output, current):
    # Optional diagnostic from the review archive. This step predates
    # point-light and direct GGX occlusion on skin. Never overwrite it.
    history = output / "rim-before-receiver.png"
    if history.exists():
        previous = validate(history, "groom", *MATRIX["rim"][:3])
        values = [img[100:240, 409:479] @ [.2126, .7152, .0722] for img in (previous, current)]
        hot = [float(np.mean(v > 190)) for v in values]
        print(f"ear / scalp (409,100,479,240) luma > 190: {hot[0]:.2%} -> {hot[1]:.2%}")
        if hot[1] >= hot[0]:
            raise ValueError("Unattenuated specular highlight behind hair")
        print("PASS: ear receiver diagnostic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEMO / "output" / "groom")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    out = options.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    command = [str(options.binary.resolve())] if options.binary else ["cargo", "run", "-p", "hs2_head", "--"]
    images = frames(out, None if options.check_only else command)
    compare(images)
    check_receiver(out, images["rim", "groom"])
