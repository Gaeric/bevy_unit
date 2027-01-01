"""R6 counterexamples: stale ID, numeric corruption and unaccounted pruning."""
import unittest

import numpy as np

from verify_skirt_bvh import compare


class BvhChecks(unittest.TestCase):
    def test_bad_query_or_counter(self):
        free = np.arange(1071)
        full = np.zeros((166, 1071, 20), '<u4')
        full[:, :, 16:] = (7, 1, 3, 3)
        direct = full.copy()
        direct[:, :, 16:] = (6, 1, 3, 2)
        self.assertEqual(compare(full, direct, free, True)['bounds']['peak'], 6)
        for word, value, error in [(12, 1, 'particle=29'), (0, 0x7fc00000, 'invalid query'),
                                   (13, 1, 'invalid query'), (3, 1, 'word=3'),
                                   (16, 7, 'wrong direct'), (17, 2, 'changed visited'),
                                   (19, 0, 'missing counters')]:
            old = direct[24, 29, word]
            direct[24, 29, word] = value
            with self.assertRaisesRegex(ValueError, error):
                compare(full, direct, free, True)
            direct[24, 29, word] = old
        with self.assertRaisesRegex(ValueError, 'missing queries'):
            compare(full, direct[1:], free, True)
