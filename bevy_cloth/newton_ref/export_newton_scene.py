"""Sample one Blender body mesh and one garment, in world space (Z-up, meters).

blender character.blend -b --python-exit-code 1 --python export_newton_scene.py -- \
    --body Body --cloth Shirt --pins NewtonPins --start 1 --end 30 --out scene.npz

NewtonPins is a vertex group on Shirt. Use a triangulated body with fixed topology;
apply topology-changing garment modifiers first so the group's indices remain valid.
The first frame of the garment is used as its initial *and* rest shape.
"""
import argparse
import sys

import bpy
import numpy as np


def sample(obj, depsgraph, meters):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        points = np.array([evaluated.matrix_world @ v.co for v in mesh.vertices], dtype=np.float32)
        faces = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
        if not len(faces):
            raise ValueError(f"{obj.name}: no triangles")
        if evaluated.matrix_world.to_3x3().determinant() < 0:
            faces = faces[:, [0, 2, 1]]
        return points * meters, faces
    finally:
        evaluated.to_mesh_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('body', 'cloth', 'pins', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True, help='inclusive')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if args.end < args.start:
        parser.error('--end must be >= --start')
    scene = bpy.context.scene
    body, cloth = (scene.objects[name] for name in (args.body, args.cloth))
    group = cloth.vertex_groups[args.pins].index
    pins = [v.index for v in cloth.data.vertices if any(g.group == group and g.weight > 0 for g in v.groups)]
    if not pins:
        raise ValueError('The pin group has no vertices with positive weight')

    scene.frame_set(args.start)
    graph = bpy.context.evaluated_depsgraph_get()
    meters = scene.unit_settings.scale_length
    garment, cloth_faces = sample(cloth, graph, meters)
    if len(garment) != len(cloth.data.vertices):
        raise ValueError('Garment modifiers changed vertex count; cannot map the pin group')
    frames = []
    for frame in range(args.start, args.end + 1):
        scene.frame_set(frame)
        points, faces = sample(body, graph, meters)
        if not frames:
            body_faces = faces
        elif points.shape != frames[0].shape or not np.array_equal(faces, body_faces):
            raise ValueError(f'Body topology changed at frame {frame}; triangulate before animation')
        frames.append(points)
    np.savez(args.out, body_frames=np.stack(frames), body_faces=body_faces,
             cloth_points=garment, cloth_faces=cloth_faces, pins=np.asarray(pins, dtype=np.int32),
             fps=scene.render.fps / scene.render.fps_base)
    print(f'{args.out}: {len(frames)} poses, {len(garment)} cloth vertices, {len(pins)} pins')


if __name__ == '__main__':
    main()
