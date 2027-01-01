"""Offline C2b controls, including contacts invisible to vertex-only checks."""

from types import SimpleNamespace
import unittest

import numpy as np

import skirt_geometry as geo
from verify_skirt_replay import check_motion
from verify_skirt_body import verify_clear


class ReplayTests(unittest.TestCase):
    tri = np.array([[0., 0., 0.], [.08, 0., 0.], [0., .08, 0.]])

    def test_transverse_and_touch(self):
        # Vertical needle entirely inside the other triangle in XY. Its edges,
        # not the large triangle's edges, cross the opposite face.
        needle = np.array([[.01, .01, -.02], [.02, .01, .02], [.01, .02, .02]])
        body = np.array([needle, self.tri, self.tri + [.08, 0., 0.]])
        hits = geo.Surface(body).hits(self.tri[None])
        self.assertEqual(hits.tolist(), [[0, 0, 1], [0, 1, 0], [0, 2, 0]])
        self.assertEqual(geo.Surface(self.tri[None]).hits(body).tolist(),
                         [[0, 0, 1], [1, 0, 0], [2, 0, 0]])

    def test_disjoint_overlapping_boxes_and_empty_grid(self):
        body = np.array([self.tri + [.05, .05, 0], self.tri + [0, 0, 1.e-7], self.tri+1])
        self.assertEqual(len(geo.Surface(body).hits(self.tri[None])), 0)
        self.assertEqual(len(geo.Surface(body).hits(self.tri[None]-2)), 0)

    def test_self_pairs_exclude_shared_particles(self):
        needle = np.array([[.01, .01, -.02], [.02, .01, .02], [.01, .02, .02]])
        surface = geo.Surface(np.array([self.tri, needle, self.tri + [.08, 0., 0.]]))
        faces = np.array([[0, 1, 2], [3, 4, 5], [1, 6, 7]])
        self.assertEqual(surface.self_hits(faces).tolist(), [[0, 1, 1]])

    def test_clearance_requires_complete_samples_and_no_touches(self):
        rows = [dict(tick=i, cuts=0, other_contacts=0, first_pair=None, top_hits=0,
                     top_first=None, self_hits=0, self_first=None) for i in range(121)]
        run = dict(name='control', rows=rows)
        verify_clear(run)
        for key, part in [('other_contacts', 'torso'), ('cuts', 'torso'),
                          ('top_hits', 'top'), ('self_hits', 'self')]:
            rows[63][key] = 1
            with self.assertRaisesRegex(ValueError, part+' intersection at tick 63'):
                verify_clear(run)
            rows[63][key] = 0
        rows.pop(1)
        with self.assertRaisesRegex(ValueError, 'missing body sample'):
            verify_clear(run)

    def test_holdout_rejects_wrong_pose_and_frozen_hem(self):
        from verify_skirt_budget import WARMUP, assess, rotations
        rest = np.array([[.1, 1., 0.], [.12, .8, 0.]])
        binding = SimpleNamespace(rest_m=rest, waist=[0], hem=[1])
        x = np.tile(rest, (WARMUP+121, 1, 1))
        x[1:, 1, 1] -= .002
        x[WARMUP:] = x[WARMUP:] @ rotations('smooth').transpose(0, 2, 1)
        with self.assertRaisesRegex(ValueError, 'wrong waist'):
            assess(x, 'sample', binding, None, {})
        with self.assertRaisesRegex(ValueError, 'missing turn lag'):
            assess(x, 'smooth', binding, None, {})

    def test_vibration_and_frozen_controls(self):
        from verify_skirt_settle import verify_motion
        old = dict(rest_d1_rms_mm=1., late_d1_rms_mm=1., stop_d2_rms_mm=2.)
        good = dict(rest_d1_rms_mm=.01, late_d1_rms_mm=.01, stop_d2_rms_mm=.5,
                    lag_mm=3., rebound_mm=2.)
        verify_motion(old, good)
        with self.assertRaisesRegex(ValueError, 'residual vibration'):
            verify_motion(old, dict(good, late_d1_rms_mm=1.))
        with self.assertRaisesRegex(ValueError, 'lost lag or rebound'):
            verify_motion(old, dict.fromkeys(good, 0.))

    def test_collapse_and_strain(self):
        points = self.tri.copy()
        points[2, 1] *= .05
        faces = np.array([[0, 1, 2]])
        edges = np.array([[0, 1], [0, 2], [1, 2]])
        row = geo.shape(points, self.tri, faces, edges)
        self.assertEqual(row['edge'], [0, 2])
        self.assertAlmostEqual(row['strain'], -.95)
        self.assertAlmostEqual(row['area_ratio'], .05)
        points[2] = points[0]
        with self.assertRaisesRegex(ValueError, 'degenerate skirt'):
            geo.shape(points, self.tri, faces, edges)

    def test_pose_and_frozen_hem(self):
        yaw = np.pi/3 * np.clip((np.arange(121)-30)/30, 0, 1)
        binding = SimpleNamespace(rest_m=self.tri, waist=[1], hem=[2])
        rigid = np.stack([self.tri @ geo.rotation(a) for a in yaw])
        with self.assertRaisesRegex(ValueError, 'frozen hem'):
            check_motion(rigid, yaw, binding)
        rigid[:, 2, 1] -= np.arange(121)*.0001
        check_motion(rigid, yaw, binding)
        with self.assertRaisesRegex(ValueError, 'waist pose'):
            check_motion(rigid[::-1], yaw, binding)
        with self.assertRaisesRegex(ValueError, 'P1 yaw'):
            check_motion(rigid, yaw[:-1], binding)
