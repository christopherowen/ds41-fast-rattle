import unittest

from tp2_boot_profile import EXPERTS, LAYERS, encode, fit, score, segments, train
from tp2_route_report import Frame, Layer


def frame(i, *experts):
    mask = sum(1 << e for e in experts)
    return Frame(i, 1, (Layer(EXPERTS, 0, 0, mask, mask),) * LAYERS)


class BootProfile(unittest.TestCase):
    def test_support_precedes_frequency_and_order_is_stable(self):
        frames = [frame(1, 381, 374), frame(2, 374), frame(3, 374), frame(5, 381, 304, 302)]
        runs = segments(frames)
        self.assertEqual(list(map(len, runs)), [3, 1])
        for ids in train(runs):
            self.assertEqual(ids[:5], [381, 374, 302, 304, 0])
            self.assertEqual(sorted(ids), list(range(EXPERTS)))

    def test_held_routes_do_not_influence_boot(self):
        warm = [[frame(2, 383)], [frame(4, 382)]]
        orders, count, held = fit(warm + [[frame(6, 383), frame(7, 383)]], 1)
        self.assertEqual((count, len(held)), (2, 1))
        other = fit(warm + [[frame(6, 0)]], 1)[0]
        self.assertEqual(encode(orders, 2, 2), encode(other, 2, 2))
        self.assertEqual(list(score(held, orders, 2)), [((20, 0), (20, 0))])
        self.assertEqual(list(score(held, orders, 384)), [((0, 0), (0, 0))])

    def test_reject_empty_groups_incomplete_permutations_and_overflow(self):
        for runs, n in [([], 0), ([[]], 0), ([[frame(1, 0)]], 1), ([[frame(1, 0)]], -1)]:
            with self.assertRaises(ValueError):
                fit(runs, n)
        good = train([[frame(1, 0)]])
        for layers, n, f in [(good[:-1], 1, 1), (good, 2, 1), (good, 1, 1 << 32),
                             (good[:-1] + [[0] * EXPERTS], 1, 1)]:
            with self.assertRaises(ValueError):
                encode(layers, n, f)
