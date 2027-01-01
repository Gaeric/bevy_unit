"""P0 regression tests. Never modify the shipped inputs."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import physics_assets as geo
import verify_physics as probe


class GeometryTests(unittest.TestCase):
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1)]

    def test_triangle_errors(self):
        for faces, error in [([(0, 1, 5)], 'face 0: invalid index 5'),
                             ([(0, 1, 0)], 'face 0: degenerate'),
                             ([(0, 1, 2), (1, 2, 3)], 'edge 1/2: inconsistent winding'),
                             ([(0, 1, 2), (1, 0, 3), (0, 1, 4)], 'edge 0/1: non-manifold'),
                             ([(0, 1, 2), (0, 3, 4)], 'vertex 0: boundary degree 4')]:
            with self.subTest(faces=faces), self.assertRaisesRegex(ValueError, error):
                count = min(5, 1 + max(i for f in faces for i in f))
                geo.topology('test', self.points[:count], faces)

    def test_bad_seam_only_after_welding(self):
        points = self.points[:3] + self.points[1:4]
        faces = [(0, 1, 2), (4, 3, 5)]
        result = geo.garment('test', points, points, faces)
        self.assertEqual(result['raw']['components'], 2)
        self.assertEqual(result['candidate']['components'], 1)
        with self.assertRaisesRegex(ValueError, 'candidate edge 1/2: inconsistent winding'):
            geo.garment('test', points, points, [faces[0], (3, 4, 5)])
        self.assertEqual(faces, [(0, 1, 2), (4, 3, 5)])

    def test_node_trs(self):
        node = dict(scale=[2, 3, 4], rotation=[.5, .5, .5, .5], translation=[1, 2, 3])
        self.assertEqual(geo.transform(node, (1, 2, 3)), (13, 4, 9))

    def test_interleaved_view(self):
        doc = dict(accessors=[dict(bufferView=0, componentType=5123, type='SCALAR',
                                   byteOffset=2, count=2)],
                   bufferViews=[dict(buffer=0, byteLength=8, byteStride=4, byteOffset=2)])
        buf = struct.pack('<6H', 0, 0, 7, 0, 8, 9)
        self.assertEqual(geo.accessor(doc, buf, 0, 'SCALAR'), [(7,), (8,)])
        doc['bufferViews'][0]['byteLength'] = 7
        with self.assertRaisesRegex(ValueError, 'accessor 0: outside buffer view'):
            geo.accessor(doc, buf, 0, 'SCALAR')

    def test_truncated_glb(self):
        data = (probe.ASSETS / probe.BODY).read_bytes()
        with self.assertRaisesRegex(ValueError, 'GLB: header/length'):
            geo.inspect_body(memoryview(data)[:-1])

    def test_corrupt_packed_hair(self):
        data = (probe.ASSETS / probe.HAIR).read_bytes()
        with self.assertRaisesRegex(ValueError, 'hair: length mismatch'):
            geo.inspect_hair(data[:-1])
        nv = struct.unpack_from('<I', data, 8)[0]
        for offset, fmt, value, error in [
            (16, '<f', math.nan, 'hair vertex 0: non-finite'),
            (16 + 56*nv, '<H', 65535, 'hair face 0: invalid index 65535'),
            (16 + 56*(9053+6), '<f', 0.5, 'tail vertex 9053: open ring seam'),
        ]:
            broken = bytearray(data)
            struct.pack_into(fmt, broken, offset, value)
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, error):
                geo.inspect_hair(broken)


class ReportTests(unittest.TestCase):
    def test_missing_and_changed_inputs(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(probe.audit(folder)['status'], 'BLOCKED')
            (folder / probe.BODY).write_bytes(b'glTF')
            report = probe.audit(folder)
            self.assertEqual(report['status'], 'FAIL')
            errors = report['inputs'][probe.BODY]['errors']
            self.assertIn('SHA-256', errors[0])
            self.assertIn('GLB: truncated header', errors[1])
            self.assertEqual(report['inputs'][probe.HAIR]['status'], 'BLOCKED')

    def test_separate_runs(self):
        with TemporaryDirectory() as tmp:
            runs = []
            for name in ('a', 'b'):
                out = Path(tmp) / name
                cmd = [sys.executable, '-B', str(probe.TOOLS / 'verify_physics.py'),
                       'assets', '--output', str(out)]
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual(run.stdout, (out / 'summary.txt').read_text())
                path = out / 'report.json'
                report = json.loads(path.read_text())
                self.assertEqual(report['status'], 'PASS')
                runs.append(report['inputs'])
            self.assertEqual(*runs)
            waist = runs[0][probe.BODY]['geometry'][geo.SKIRT]['candidate']['boundaries'][0]
            self.assertEqual([round(v, 3) for v in waist['y_m']], [1.397, 1.412])
            locks = runs[0][probe.HAIR]['geometry']['locks']
            self.assertAlmostEqual(locks[0]['length_m'], .34526, places=5)
            retry = subprocess.run(cmd, capture_output=True, timeout=30)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(json.loads(path.read_text()), report)


if __name__ == '__main__':
    unittest.main()
