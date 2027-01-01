"""Fault injection on the packed curl grids, independent of the Rust solver."""
import unittest

import numpy as np

from verify_curls import ASSETS, HAIR, failures, inspect


class CurlTests(unittest.TestCase):
    def setUp(self):
        vertices = np.fromfile(ASSETS/HAIR, '<f4', count=15589*14, offset=16).reshape(-1, 14)
        rest = vertices[12134:15276, :9].reshape(2, 1571, 9)
        self.frames = np.repeat(rest[None], 121, axis=0)

    def test_frozen_and_crossing(self):
        m = inspect(self.frames)
        m['nearest'] = {'head0': {'contacts': 0}}
        self.assertEqual(failures(m), ['frozen'])
        m['nearest']['head0']['contacts'] = 1
        self.assertIn('contact', failures(m))

    def test_seam_and_root(self):
        self.frames[63, 1, 8, 0] += .01
        with self.assertRaisesRegex(ValueError, 'open seam'):
            inspect(self.frames)
        self.frames[63, 1, 0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'root drift'):
            inspect(self.frames)

    def test_flip_and_coil_reversal(self):
        self.frames[35, 0, 1500, 6:9] *= -1
        self.frames[37, 1, 25*9:71*9, 2] *= -1
        m = inspect(self.frames)
        m['nearest'] = {'head0': {'contacts': 0}}
        self.assertIn('flip', failures(m))
        self.assertIn('coil', failures(m))

    def test_missing_or_nonfinite(self):
        with self.assertRaisesRegex(ValueError, 'invalid frame'):
            inspect(self.frames[:-1])
        self.frames[60, 0, -1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'invalid frame'):
            inspect(self.frames)
