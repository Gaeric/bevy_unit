"""Replay a skinned body cache; simulate (do not replay) the garment in Newton 1.8.

python3 -m pip install 'newton[examples]==1.8.0'
python3 newton_pinned_cloth.py --cache scene.npz
See export_newton_scene.py for the Blender exporter. World space is Z-up, in meters.
"""
import numpy as np
import warp as wp

import newton
import newton.examples


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        with np.load(args.cache, allow_pickle=False) as cache:
            self.poses = cache['body_frames']  # [frames, vertices, 3], constant topology
            body_faces = cache['body_faces'].ravel()
            garment = cache['cloth_points']
            triangles = cache['cloth_faces'].ravel()
            pins = cache['pins']
            fps = float(cache['fps'])
        if not (fps > 0 and args.substeps > 0 and args.iterations > 0):
            raise ValueError('fps, substeps and iterations must be positive')
        if not len(pins) or np.min(pins) < 0 or np.max(pins) >= len(garment):
            raise ValueError('pins must be nonempty garment vertex indices')
        self.frame_dt = 1 / fps
        self.substeps = args.substeps
        self.frame = 0
        self.sim_time = 0.0

        builder = newton.ModelBuilder()
        # Identity pose: the collider points already include skinning and world transform.
        body = newton.Mesh(self.poses[0], body_faces, compute_inertia=False)
        cfg = newton.ModelBuilder.ShapeConfig(is_visible=False, mu=0.0)
        builder.add_shape_mesh(body=-1, mesh=body, cfg=cfg)
        # Example material in SI units, not a calibration to the Bevy garment.
        builder.add_cloth_mesh(pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0,
                               vel=wp.vec3(0.0), vertices=[wp.vec3(p) for p in garment],
                               indices=triangles.tolist(), density=0.2, tri_ke=500.0,
                               tri_ka=500.0, edge_ke=0.005, particle_radius=0.003)
        for vertex in pins:
            builder.particle_mass[vertex] = 0.0
            builder.particle_flags[vertex] &= ~int(newton.ParticleFlags.ACTIVE)
        builder.color()
        self.model = builder.finalize()
        self.body = body.mesh  # the actual Warp mesh used by collision queries
        # Only one shape. Cover ALL poses so broad-phase culling never uses bind-pose bounds.
        lo = self.poses.min(axis=(0, 1))
        hi = self.poses.max(axis=(0, 1))
        self.model.shape_collision_aabb_lower.assign(lo[None, :])
        self.model.shape_collision_aabb_upper.assign(hi[None, :])
        self.model.shape_collision_radius.assign([float(np.linalg.norm(np.maximum(abs(lo), abs(hi))))])
        self.model.soft_contact_mu = 0.0
        self.state = self.model.state()
        self.next_state = self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_gap=0.01)
        self.contacts = self.pipeline.contacts()
        self.solver = newton.solvers.SolverVBD(self.model, iterations=args.iterations,
                                               particle_enable_self_contact=args.self_contact)
        self.viewer.set_model(self.model)

    def step(self):
        # One animation sample per frame, held across substeps, no looping/teleport at EOF.
        if self.frame + 1 < len(self.poses):
            before, after = self.poses[self.frame:self.frame + 2]
            self.body.points.assign(after)
            self.body.velocities.assign((after - before) / self.frame_dt)
            self.body.refit()
            self.frame += 1
        else:
            self.body.velocities.zero_()
        dt = self.frame_dt / self.substeps
        for _ in range(self.substeps):
            self.state.clear_forces()
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, dt)
            self.state, self.next_state = self.next_state, self.state
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        # Draw the live collision points, not a second copy of the bind-pose body.
        self.viewer.log_mesh('animated_body', self.body.points, self.body.indices,
                             color=(0.65, 0.68, 0.72), backface_culling=False)
        self.viewer.end_frame()


if __name__ == '__main__':
    parser = newton.examples.create_parser()
    parser.add_argument('--cache', required=True)
    parser.add_argument('--substeps', type=int, default=6)
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument('--self-contact', action='store_true')
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
