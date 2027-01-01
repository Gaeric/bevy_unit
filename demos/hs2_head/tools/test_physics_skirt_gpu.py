"""Failure controls for the GPU skirt reader. Synthetic frames, no adapter needed."""

from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_physics as p0
import verify_skirt as c1
import verify_skirt_gpu as gpu


class SkirtReadbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mesh = c1.read_skirt((p0.ASSETS / p0.BODY).read_bytes())
        cls.binding = c1.build_map(mesh)
        cls.pairs = c1.check_seams(mesh, cls.binding)
        cls.rest = cls.binding.rest_m
        cls.dropped = list(cls.rest)
        for i in cls.binding.hem:
            x, y, z = cls.rest[i]
            cls.dropped[i] = (x, y-.001, z)

    def sample(self, *steps):
        with TemporaryDirectory() as folder, patch.dict(gpu.TICKS, still=len(steps)):
            path = Path(folder) / 'sample.f32'
            path.write_bytes(b''.join(struct.pack('<3f', *p) for step in (self.rest, *steps)
                                      for p in step))
            return list(gpu.measure(path, 'still', self.binding, self.pairs))

    def test_drop_and_missing_data(self):
        rows = self.sample(self.dropped)
        self.assertAlmostEqual(rows[1]['hem_drop_m'], .001, delta=gpu.EPS_M)
        with self.assertRaisesRegex(ValueError, 'wrong frame count'):
            self.sample(self.dropped[:-1])
        with self.assertRaisesRegex(ValueError, 'missing hem drop'):
            self.sample(self.rest)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.sample(self.dropped, self.dropped)

    def test_bad_particle(self):
        h = self.binding.hem[0]
        pin = self.binding.waist[0]
        for i, bad, error in [(h, (0, float('nan'), 0), f'particle {h}: nonfinite'),
                              (pin, (0, 0, 0), f'waist {pin}: expected')]:
            broken = self.dropped.copy()
            broken[i] = bad
            with self.assertRaisesRegex(ValueError, error):
                self.sample(broken)

    def test_collapse(self):
        with self.assertRaisesRegex(ValueError, 'face 47: invalid'):
            gpu.relative_changes('face', [0], [1], [47])

    def test_open_render_seam(self):
        a, b = self.pairs[0]
        render = self.binding.render_positions
        broken = list(render(self.dropped))
        broken[b] = (0, 0, 0)
        with patch.object(c1.SkirtMap, 'render_positions', side_effect=[render(self.rest), broken]):
            with self.assertRaisesRegex(ValueError, f'tick 1 seam gap {a}/{b}'):
                self.sample(self.dropped)

    def test_missing_collider_or_control(self):
        off = dict(min_gap_m={k: dict(value=-.001) for k in gpu.PROXIES})
        on = dict(min_gap_m={k: dict(value=.001) for k in gpu.PROXIES})
        gpu.check_response(off, on)
        with self.assertRaisesRegex(ValueError, 'no penetration in off control'):
            gpu.check_response(on, on)
        on['min_gap_m']['thigh_xn']['value'] = -.001
        with self.assertRaisesRegex(ValueError, 'thigh_xn: contact missing'):
            gpu.check_response(off, on)
