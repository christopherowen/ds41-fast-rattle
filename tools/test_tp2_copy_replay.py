"""Host checks for the conservative attribution of zero-hit local steps."""
from collections import defaultdict
from itertools import product
import unittest

from tp2_copy_replay import Hit, fallback, skeleton_bounds


def hit(pos, rows=2, accepted=0, source="skeleton"):
    return Hit("case", pos, 0, source, 0, (9,) * rows, accepted)


class Attribution(unittest.TestCase):
    def test_bounds_match_brute_force_with_alternative_caps(self):
        choices = [
            [hit(1), hit(1, 3)],
            [hit(2, source="exact"), hit(2, 4, source="exact")],
            [hit(3, 3, 2), hit(3, 4, 3)],
            [hit(4, 2, 2, "pld")],
            [hit(5, 5), hit(5, 8)],
            [hit(6, 4, 0, "exact")],
        ]
        all_hits = [h for options in choices for h in options]
        results = defaultdict(list)
        for trial in product(*[[None, *opts] for opts in choices]):
            taken = [h for h in trial if h]
            key = (len(taken), sum(h.accepted == 0 for h in taken),
                   sum(h.count for h in taken), sum(h.accepted for h in taken))
            results[key].append(sum(h.accepted == 0 and h.source == "skeleton" for h in taken))
        for counts, structural in results.items():
            actual = dict(zip(("steps", "zero", "draft_rows", "accepted"), counts))
            self.assertEqual(skeleton_bounds(all_hits, actual), (min(structural), max(structural)))

    def test_cannot_count_two_cap_choices_at_one_position(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            skeleton_bounds([hit(1), hit(1, 5)], dict(steps=2, zero=2, accepted=0, draft_rows=7))

    def test_only_structural_matches_may_change(self):
        with self.assertRaisesRegex(ValueError, "non-structural"):
            fallback([hit(1, source="exact")], [])
        with self.assertRaisesRegex(ValueError, "unexpected new"):
            fallback([], [hit(1)])
