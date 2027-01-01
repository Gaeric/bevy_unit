"""Reject fallback mislabeled as tail64 and differences outside the displayed frames."""

import unittest

import numpy as np

from verify_skirt_tail64 import compare, schedule, uniforms


class Tail64Tests(unittest.TestCase):
    def test_schedule_rejects_partial_or_repeated(self):
        text = ('particles=1113 stretch=3235 solver=ColoredGs colors=10 bend=3131 bend_colors=21 '
                'dynamic=42 tethers=0 substeps=24 iterations=4\n')
        text += ''.join(f'GS sequence={i} stretch_tail=3 bend_tail=6\n' for i in range(1, 166))
        self.assertEqual(schedule(text, True)['internal_dispatches_per_tick'], 2304)
        for bad in (text.replace('bend_tail=6', 'bend_tail=0', 1),
                    text.replace('sequence=2 ', 'sequence=1 '), text.rsplit('\n', 2)[0]):
            with self.assertRaises(ValueError):
                schedule(bad, True)
        with self.assertRaises(ValueError):
            schedule(text, False)

    def test_uniform_transition_and_missing_samples(self):
        sizes = [64] + [0]*75 + [6144]*30 + [64] + [0]*59
        text = ''.join(f'Rigid uniform sequence={i} bytes={n}\n' for i, n in enumerate(sizes))
        self.assertEqual(uniforms(text)['writes'], 32)
        for bad in (text.replace('106 bytes=64', '106 bytes=0'), text.replace('6144', '64', 1),
                    text.rsplit('\n', 2)[0]):
            with self.assertRaises(ValueError):
                uniforms(bad)

    def test_first_difference_in_warmup(self):
        a = np.zeros((166, 1113, 3), '<f4')
        b = a.copy()
        b[23, 910, 1] = -0.0
        b[165, 1, 2] = 1.0
        with self.assertRaisesRegex(ValueError, 'sequence=23 particle=910 axis=1'):
            compare(a, b)
        a[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            compare(a, a)
