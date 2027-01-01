"""H4: reject stale angular response, broken seams, contact and missed ticks."""
import unittest

import numpy as np

from verify_fringe import GROUPS, inspect, smooth_reference
from verify_physics import ASSETS, HAIR
from verify_smooth import clearance, ponytail


class SmoothTests(unittest.TestCase):
    def test_wrong_cloth_contact_or_tick(self):
        rows = [dict(tick=i, group=g, part=p, gap_m=.001, hair=5, body=7, contacts=0)
                for i in range(121) for g in ('tail','left','right') for p in ('head','torso','top','ear')]
        self.assertEqual(len(clearance(rows)), 12)
        for change in (dict(tick=1), dict(gap_m=0, contacts=1), dict(gap_m=np.nan), dict(body=4622)):
            copy = rows.copy()
            copy[2] = {**copy[2], **change}
            with self.assertRaises(ValueError):
                clearance(copy)
        with self.assertRaises(ValueError):
            clearance(rows[1:])

    def test_frozen_and_open_tail(self):
        asset = np.fromfile(ASSETS/HAIR, '<f4', offset=16, count=15589*14).reshape(-1,14)
        data = np.repeat(asset[None,9053:12134,:9], 121, axis=0)
        with self.assertRaisesRegex(ValueError, 'missing tail response'):
            ponytail(data)
        data[37,6,0] += .01
        with self.assertRaisesRegex(ValueError, 'tail seam'):
            ponytail(data)

    def test_wrong_fringe_time(self):
        asset = np.fromfile(ASSETS/HAIR, '<f4', offset=16, count=15589*14).reshape(-1,14)
        data = np.repeat(asset[None,5625:9053,:9], 121, axis=0)
        for g, (start,w,inset) in enumerate(GROUPS):
            panel = data[:,start:start+w*(22+inset)+144,:3]
            panel[:] = smooth_reference(panel[0].astype(float)*100, g)/100
        self.assertEqual(len(inspect(data, smooth=True)), 3)
        data[33] = data[32]
        with self.assertRaisesRegex(ValueError, 'smooth response mismatch'):
            inspect(data, smooth=True)
