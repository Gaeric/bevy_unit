"""C1: real skirt and deliberately broken bindings. No solver or GPU."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_physics as p0
import verify_skirt as skirt


class SkirtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = skirt.read_skirt((p0.ASSETS / p0.BODY).read_bytes())
        cls.binding = skirt.build_map(cls.mesh)
        ids = cls.binding.render_to_particle
        cls.seams = [(ids.index(j), i) for i, j in enumerate(ids) if ids.index(j) != i]

    def test_particle_topology_and_render_slots(self):
        b = self.binding
        self.assertEqual((len(b.render_to_particle), len(b.rest_m), len(b.particle_triangles)),
                         (1135, 1113, 2122))
        self.assertEqual(len(self.seams), 22)
        self.assertEqual(b.render_positions(b.rest_m), self.mesh.points_m)
        self.assertEqual(b.particle_triangles, tuple(tuple(b.render_to_particle[i] for i in f)
                                                    for f in self.mesh.triangles))
        edges = Counter(tuple(sorted((a, c))) for f in b.particle_triangles
                        for a, c in zip(f, f[1:] + f[:1]))
        self.assertEqual(set(edges.values()), {1, 2})
        boundary = {i for edge, uses in edges.items() if uses == 1 for i in edge}
        self.assertEqual((len(b.waist), len(b.hem)), (42, 62))
        self.assertEqual(set(b.waist), {i for i in boundary if b.rest_m[i][1] > 1.39})
        self.assertEqual(set(b.hem), {i for i in boundary if b.rest_m[i][1] < 1.24})
        self.assertEqual(skirt.area_m2((0, 0, 1), (3, 0, 1), (0, 4, 1)), 6)

    def test_split_particle_invisible_at_rest(self):
        b = self.binding
        a, i = self.seams[0]
        ids = list(b.render_to_particle)
        extra = b.rest_m[ids[i]]
        ids[i] = len(b.rest_m)
        broken = replace(b, render_to_particle=tuple(ids), rest_m=b.rest_m + (extra,))
        self.assertEqual(broken.render_positions(broken.rest_m), self.mesh.points_m)
        with self.assertRaisesRegex(ValueError, f'split seam vertices {a}/{i}'):
            skirt.verify(self.mesh, broken)

    def test_false_weld(self):
        ids = list(self.binding.render_to_particle)
        ids[1] = ids[0]
        with self.assertRaisesRegex(ValueError, 'false weld vertices 0/1'):
            skirt.verify(self.mesh, replace(self.binding, render_to_particle=tuple(ids)))

    def test_open_deformed_seam_and_freeze(self):
        a, i = self.seams[-1]
        broken = list(self.mesh.points_m)
        x, y, z = broken[i]
        broken[i] = (x+.001, y, z)
        for output, error in [(broken, f'bend: seam gap vertices {a}/{i}'),
                              (self.mesh.points_m, 'bend vertex [0-9]+: expected')]:
            with self.subTest(error=error), patch.object(skirt.SkirtMap, 'render_positions',
                                                        side_effect=[self.mesh.points_m, output]):
                with self.assertRaisesRegex(ValueError, error):
                    skirt.verify(self.mesh, self.binding)

    def test_changed_face(self):
        faces = self.binding.particle_triangles
        a, b, c = faces[0]
        for face, error in [((a, a, c), 'expected .* m², got 0.0'),
                            ((a, c, b), 'changed corner order')]:
            broken = replace(self.binding, particle_triangles=(face,) + faces[1:])
            with self.subTest(face=face), self.assertRaisesRegex(ValueError, 'face 0: ' + error):
                skirt.verify(self.mesh, broken)

    def test_reproducible_export(self):
        with TemporaryDirectory() as tmp:
            results = []
            for name in ('a', 'b'):
                output = Path(tmp) / name
                cmd = [sys.executable, '-B', str(p0.TOOLS / 'verify_skirt.py'), '--output', str(output)]
                run = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual(run.stdout, (output / 'summary.txt').read_text())
                report = json.loads((output / 'report.json').read_text())
                self.assertEqual(report['status'], 'PASS')
                data = (output / 'map.json').read_bytes()
                self.assertEqual(report['map_sha256'], sha256(data).hexdigest())
                saved = skirt.SkirtMap(**json.loads(data))
                self.assertEqual(saved.render_positions(saved.rest_m), tuple(map(list, self.mesh.points_m)))
                results.append((report['metrics'], data))
            self.assertEqual(*results)
            metrics = report['metrics']
            self.assertEqual(metrics['rest']['max_error_m'], 0)
            self.assertEqual(metrics['bend']['max_seam_gap_m'], 0)
            self.assertGreater(metrics['bend']['min_hem_m'], .02)
            self.assertGreater(metrics['rest_area']['min_m2'], 0)
            retry = subprocess.run(cmd, capture_output=True, timeout=30)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(json.loads((output / 'report.json').read_text()), report)


if __name__ == '__main__':
    unittest.main()
