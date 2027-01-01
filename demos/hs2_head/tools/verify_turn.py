"""Render and independently recheck a fixed-camera H2b ponytail turn. Requires Pillow."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageChops, ImageStat

from verify_physics import ASSETS, BODY, HAIR, ROOT, revision


SIZE = (384, 448)
LAST = 120
CHECK = 64
# One shot uses the real default path, not a replay pretending to be the default.
SHOTS = {
    'static': [],
    'frozen': ['--turn-tick', str(CHECK)],
    'no-shadow': ['--turn-tick', str(CHECK), '--no-hair-shadow'],
    'no-shadow-rigid': ['--turn-tick', str(CHECK), '--no-hair-shadow', '--rigid-tail'],
    'rigid': ['--turn-tick', '0', '--turn-end', str(LAST), '--rigid-tail'],
    'moving': ['--turn-tick', '0', '--turn-end', str(LAST)],
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def capture(binary, folder):
    for name, flags in SHOTS.items():
        dest = folder / (name if '--turn-end' in flags else name + '.png')
        cmd = [binary, '--view', 'tail', '--width', '384', '--height', '448',
               '--samples', '1', '--output', dest, *flags]
        print('Capturing', name, flush=True)
        with (folder / f'{name}.log').open('w') as log:
            subprocess.run(cmd, cwd=ROOT, check=True, timeout=300, stdout=log,
                           stderr=subprocess.STDOUT, env={**os.environ, 'NO_COLOR': '1',
                           'RUST_LOG': 'warn,hs2_head=info,bevy_render::renderer=info'})


def image(folder, name, tick=None):
    path = folder / (name + '.png') if tick is None else folder / name / f'{tick:04}.png'
    with Image.open(path) as src:
        check(src.size == SIZE, f'{path}: wrong size')
        rgb = src.convert('RGB')
    check(ImageStat.Stat(rgb).stddev[0] > 5, f'{path}: blank frame')
    return rgb


def delta(a, b):
    return ImageChops.difference(a, b).convert('L')


def pixels(diff, threshold):
    return sum(diff.histogram()[threshold:])


def inspect(folder, report):
    adapters = set()
    for name, flags in SHOTS.items():
        text = (folder / f'{name}.log').read_text()
        adapter = re.search(r'AdapterInfo \{ (.+?) \}', text)
        check(adapter, f'{name}: missing adapter data')
        adapters.add(adapter[1])
        count = LAST + 1 if '--turn-end' in flags else 1
        check(text.count('Readback ') == count and text.count('Saved ') == count,
              f'{name}: incomplete readback')
        check(text.count(' bake complete (v0)') == 5, f'{name}: incomplete bakes')
        if flags:
            rigid = str('--rigid-tail' in flags).lower()
            shadow = str('--no-hair-shadow' not in flags).lower()
            check(f'rigid_tail={rigid}, hair_shadow={shadow}' in text, f'{name}: wrong switches')
        if count > 1:
            requests = re.findall(r'Requesting turn tick (\d+)', text)
            check(list(map(int, requests)) == list(range(count)), f'{name}: wrong tick sequence')
    check(len(adapters) == 1 and '' not in adapters, 'missing or inconsistent adapter')
    report['adapter'] = adapters.pop()
    static = image(folder, 'static')
    frozen = image(folder, 'frozen')
    metrics = []
    report['frames'] = metrics
    last_moving = None
    for tick in range(LAST + 1):
        moving = image(folder, 'moving', tick)
        rigid = image(folder, 'rigid', tick)
        diff = delta(moving, rigid)
        count = pixels(diff, 8)
        metrics.append(dict(tick=tick, changed_pixels=count))
        if tick <= 30:
            check(pixels(delta(static, moving), 3) <= 8 and pixels(delta(static, rigid), 3) <= 8,
                  f'tick {tick}: neutral pose changed')
        if tick == CHECK:
            single_error = pixels(delta(moving, frozen), 3)
            report['seek_mismatch_pixels'] = single_error
            check(single_error <= 8, f'tick {tick}: replay differs from direct seek')
            no_shadow = delta(image(folder, 'no-shadow'), image(folder, 'no-shadow-rigid'))
            # Require a visible change even without cast shadows, plus a separate
            # response at pixels where all other effects cancel in the control.
            report['geometry_pixels'] = pixels(no_shadow, 8)
            mask = no_shadow.point(lambda d: 255 if d <= 1 else 0)
            shadow = ImageChops.multiply(diff, mask)
            report['shadow_pixels'] = pixels(shadow, 8)
            check(report['geometry_pixels'] >= 100, 'no moving silhouette/shading')
            check(report['shadow_pixels'] >= 10, 'no isolated shadow response')
        if 61 <= tick <= 72:
            check(pixels(delta(rigid, frozen_rigid), 3) <= 8, f'tick {tick}: rigid camera drift')
            check(pixels(delta(moving, last_moving), 8) >= 30, f'tick {tick}: frozen swing')
        if tick == 60:
            frozen_rigid = rigid
        last_moving = moving
    peak = max(metrics[60:], key=lambda item: item['changed_pixels'])
    report['peak_after_stop'] = peak
    check(metrics[LAST]['changed_pixels'] < peak['changed_pixels'] * .5, 'motion not decaying')


def preview(folder, path, titles=('RIGID', 'DYNAMIC   /   13 x 16'), first_phase='REST', previous=None):
    import av
    from PIL import ImageDraw, ImageFont

    width, height = SIZE
    font = ImageFont.load_default(size=15)
    with av.open(str(path), 'w') as video:
        stream = video.add_stream('libx264', rate=60)
        codec = stream.cctx if hasattr(stream, 'cctx') else stream.codec_context
        codec.width, codec.height = width * 2, height + 64
        codec.pix_fmt = 'yuv420p'
        codec.options = {'crf': '15'}
        for repeat in (1, 3):
            for tick in range(LAST + 1):
                canvas = Image.new('RGB', (width * 2, height + 64), '#0e1622')
                draw = ImageDraw.Draw(canvas)
                for i, label in enumerate(('rigid', 'moving')):
                    frame = image(previous, 'moving', tick) if previous and not i else image(folder, label, tick)
                    canvas.paste(frame, (width * i, 32))
                    title = titles[i]
                    draw.text((16 + width*i, 9), title, font=font, fill='#c4d1df')
                draw.line((width, 6, width, height + 26), fill='#36485a')
                speed = '1x' if repeat == 1 else '1/3x'
                phase = first_phase if tick <= 30 else 'TURN' if tick <= 60 else 'SETTLE'
                draw.text((16, height+39), f'{speed}    {phase}    tick {tick:03}', font=font)
                draw.rectangle((240, height+46, 752, height+48), fill='#36485a')
                draw.rectangle((240, height+46, 240+512*tick//LAST, height+48), fill='#61dccd')
                for _ in range(repeat):
                    video.mux(stream.encode(av.VideoFrame.from_image(canvas)))
        video.mux(stream.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--binary', type=Path)
    source.add_argument('--check-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', type=Path, help='optional MP4 path (requires PyAV/libx264)')
    args = parser.parse_args()
    folder = args.output.resolve()
    report = dict(experiment='H2b', status='FAIL', resolution=SIZE, ticks=[0, LAST], check_tick=CHECK)
    if args.binary:
        folder.mkdir(parents=True, exist_ok=False)
    try:
        if args.binary:
            inputs = [args.binary, ASSETS / BODY, ASSETS / HAIR, Path(__file__)]
            report['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
            report['revision'] = revision()
            capture(args.binary.resolve(), folder)
        inspect(folder, report)
        report['status'] = 'PASS'
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    summary = json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2)
    print(summary)
    if args.binary:
        (folder / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        (folder / 'summary.txt').write_text(summary + '\n')
    if args.preview and report['status'] == 'PASS':
        if args.preview.exists():
            parser.error('choose a new preview filename')
        preview(folder, args.preview)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
