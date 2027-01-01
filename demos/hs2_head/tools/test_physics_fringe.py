"""H3c controls: a pierced lock, wrong tick, detached ribbon and opaque ray blockers."""
import unittest
import numpy as np

from verify_fringe import ASSETS, HAIR, contacts, inspect, visibility_loss


class FringeTests(unittest.TestCase):
    def test_contact_and_tick(self):
        rows = [dict(tick=t, group=g, zone=z, part=p, gap_m=0 if h else .001, contacts=h)
                for t in range(121) for g in range(3) for z in range(5)
                for p in ('head', 'ear', 'curls') for h in [(157, 26, 28)[g] if not z and p == 'head' else 0]]
        self.assertEqual(len(contacts(rows)), 9)
        rows[-1].update(gap_m=0, contacts=1)
        with self.assertRaisesRegex(ValueError, 'changed contact'):
            contacts(rows)
        rows[-1]['tick'] -= 1
        with self.assertRaisesRegex(ValueError, 'wrong sample'):
            contacts(rows)

    def test_fringe_and_anchor(self):
        v = np.fromfile(ASSETS/HAIR, '<f4', offset=16, count=15589*14).reshape(-1, 14)
        data = np.repeat(v[None, 5625:9053, :9], 121, axis=0)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            inspect(data)
        data[62, 2044:2046, 0] += .02
        with self.assertRaisesRegex(ValueError, 'detached ribbon'):
            inspect(data)

    def test_contact_map_sample_integrity(self):
        from verify_contact_map import validate_samples
        rows = [dict(tick=t, vertex=v, control=.3, dynamic=.4, drop=-.1)
                for t in (31, 32, 61, 62) for v in [*range(33), 9314]]
        validate_samples(rows, 10000)
        for patch in (dict(vertex=1), dict(vertex=-1), dict(drop=np.nan), dict(drop=.1),
                      dict(vertex=33), dict(tick=63)):
            with self.assertRaises(ValueError):
                validate_samples([*rows[:-1], {**rows[-1], **patch}], 10000)

    def test_two_sided_nearest_occluder(self):
        t = np.array([[-1., -1., 22.5], [2., -1., 22.5], [-1., 2., 22.5]])
        faces = np.stack([t+[0, 0, 5], t[::-1], t-[0, 0, 30]])
        ray = np.array([[0., 0., 1.]])
        self.assertAlmostEqual(visibility_loss(np.zeros(3), ray, faces), .5)
        self.assertEqual(visibility_loss(np.array([1., 1., 0.]), ray, faces), 0.)
        self.assertEqual(visibility_loss(np.zeros(3), ray, faces+100), 0.)
