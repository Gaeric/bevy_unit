"""C2b: same orthographic camera, smooth shaded render surfaces and timed comparison."""

from functools import lru_cache
from pathlib import Path
import struct
import subprocess

import av
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from physics_assets import require
from skirt_geometry import norm, rotation


W, H, SS = 640, 600, 2
SIZE = (2*W, 800)
CAMERA = dict(azimuth_deg=30, center_y_m=1.224, px_per_m=1330, supersampling=SS)
VIEW = rotation(np.radians(CAMERA['azimuth_deg'])).T @ np.diag([-1., -1., -1.])
WHITE, MUTED, AQUA, AMBER = '#eff6ff', '#a6bbce', '#56e1df', '#ff9c67'


def shade(xyz, faces, albedo):
    view = xyz @ VIEW
    a, b, c = view[faces].transpose(1, 0, 2)
    normal = np.zeros_like(view)
    # VIEW includes the screen Y flip (negative determinant).
    np.add.at(normal, faces, np.cross(c-a, b-a)[:, None])
    normal /= np.maximum(1e-16, norm(normal)[:, None])
    nx, ny, nz = normal.T
    light = .42 + .65*np.maximum(0, -.51*nx - .54*ny + .67*nz)
    rim = np.maximum(0, .93*nx - .3*ny + .2*nz)**4
    rgb = light[:, None]*albedo + rim[:, None]*[45, 53, 60]
    view[:, :2] += [0, CAMERA['center_y_m']]
    view[:, :2] = SS*(view[:, :2]*CAMERA['px_per_m'] + [W/2, H/2])
    return np.column_stack([view, rgb])[faces]


def paint(rest, hem, waist):
    # Material-space panel bands reveal rotation without drawing the whole wire mesh.
    phase = np.arctan2(rest[:, 0], rest[:, 2]+.025)
    color = (1 + .10*np.cos(12*phase))[:, None]*[49, 177, 207]
    color[hem] = [157, 247, 238]
    color[waist] = [26, 95, 146]
    return color


def render(proc, body, cloth):
    triangles = np.concatenate([body, cloth]).astype('<f4')
    proc.stdin.write(struct.pack('<I', len(triangles)) + triangles.tobytes())
    proc.stdin.flush()
    image = Image.frombytes('RGB', (W*SS, H*SS), proc.stdout.read(3*W*H*SS*SS))
    return image.resize((W, H), Image.Resampling.LANCZOS)


@lru_cache(None)
def font(size):
    return ImageFont.load_default(size=size)


def label(draw, x, y, text, size=18, color=WHITE, anchor='lm'):
    draw.text((x, y), text, font=font(size), fill=color, anchor=anchor)


def panel(image, side, tick, rows):
    x = side*W
    draw = ImageDraw.Draw(image)
    label(draw, x+26, 93, ('Colored GS', 'Jacobi')[side], 28)
    row = rows[tick]
    for col, (name, value, color) in enumerate([
            ('Cut pairs', str(row['cuts']), AMBER),
            ('Peak |strain|', f"{abs(row['strain']):.1%}", WHITE),
            ('Min area / rest', f"{row['area_ratio']:.1%}", AQUA)]):
        left = x+24+col*207
        label(draw, left, 691, name, 17, MUTED)
        label(draw, left, 720, value, 24, color)
        # Same axes on both sides. A vertical cursor links extrema to the replay.
        key = ('cuts', 'strain', 'area_ratio')[col]
        scale = max((800, 1, 1)[col], max(abs(r[key]) for r in rows))
        line = [(left+1.45*i, 782-39*abs(r[key])/scale) for i, r in enumerate(rows)]
        draw.line(line, fill=color, width=2)
        px, py = line[tick]
        draw.line((px, 741, px, 785), fill=WHITE)
        draw.ellipse((px-3, py-3, px+3, py+3), fill=WHITE)


def compose(images, tick, runs, speed):
    frame = Image.new('RGB', SIZE, '#0d1422')
    for side, image in enumerate(images):
        frame.paste(image, (side*W, 62))
        panel(frame, side, tick, runs[side]['rows'])
    draw = ImageDraw.Draw(frame)
    draw.line((W, 62, W, 800), fill='#3d5064', width=2)
    label(draw, 24, 30, 'C2b    /    CONTACT', 20)
    label(draw, 244, 30, 'Skirt', 19, AQUA)
    label(draw, 312, 30, 'Torso' if speed == 1 else 'Torso  18%', 19, AMBER)
    stage = 'SETTLE' if tick <= 30 else ('TURN' if tick <= 60 else 'STOPPED')
    label(draw, W, 30, f'{stage}    /    {min(60, max(0, tick*2-60))} deg', 20, WHITE, 'mm')
    label(draw, 920, 30, f'{speed}x', 20, AQUA)
    label(draw, 1010, 30, f'Tick  {tick:03}   /   {tick/60:.2f} s', 20)
    draw.line((0, 60, tick*2*W/120, 60), fill=AQUA, width=3)
    return frame


def movie(folder, scratch, torso, binding, runs):
    exe = scratch/'raster'
    subprocess.run(['rustc', '--edition=2024', '-O', str(Path(__file__).with_name('skirt_raster.rs')),
                    '-o', str(exe)], check=True, timeout=60)
    # Merge duplicate body positions for shading only. Intersection IDs keep original order.
    body, ids = np.unique(torso.reshape(-1, 3), axis=0, return_inverse=True)
    body_faces = ids.reshape(-1, 3)
    faces = np.array(binding.particle_triangles)
    colors = paint(np.array(binding.rest_m), binding.hem, binding.waist)
    important = {0, 60, 120}
    for run in runs:
        for key in ('first_cut', 'peak_cut', 'peak_strain', 'min_area'):
            if run[key]:
                important.update(range(run[key]['tick']-1, run[key]['tick']+2))
    with subprocess.Popen([exe, str(W*SS), str(H*SS)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for tick, yaw in enumerate(runs[0]['yaw']):
            torso_mesh = shade(body @ rotation(yaw), body_faces, [246, 119, 71])
            images = [render(proc, torso_mesh, shade(r['points'][tick], faces, colors)) for r in runs]
            if tick == 0:
                require(images[0].tobytes() == images[1].tobytes(), 'rest cameras differ')
            if tick in important:
                compose(images, tick, runs, 1).save(folder/f'tick-{tick:03}.png')
                ImageChops.difference(*images).save(folder/f'diff-{tick:03}.png')
            for side, image in enumerate(images):
                (scratch/f'{tick}-{side}-1').write_bytes(image.tobytes())
                cloth = shade(runs[side]['points'][tick], faces, colors)
                clear = render(proc, torso_mesh[:0], cloth)
                (scratch/f'{tick}-{side}-4').write_bytes(Image.blend(clear, image, .18).tobytes())
        proc.stdin.close()
        require(proc.wait(timeout=10) == 0, 'rasterizer failed')
    path = folder/'skirt.mp4'
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=60)
        stream.width, stream.height = SIZE
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '15', 'preset': 'veryfast', 'threads': '2'}
        for repeat in (1, 4):
            for tick in range(121):
                images = [Image.frombytes('RGB', (W, H), (scratch/f'{tick}-{i}-{repeat}').read_bytes())
                          for i in range(2)]
                frame = compose(images, tick, runs, 1/repeat)
                for _ in range(repeat):
                    for packet in stream.encode(av.VideoFrame.from_image(frame)):
                        container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as video:
        count = 0
        for i, frame in enumerate(video.decode(video=0)):
            require(frame.pts*frame.time_base*60 == i and (frame.width, frame.height) == SIZE,
                    f'bad video frame {i}')
            count += 1
        require(count == 605, 'missing video frames')
    return dict(frames=count, fps=60, size=SIZE, camera=CAMERA, speeds=[1, .25])
