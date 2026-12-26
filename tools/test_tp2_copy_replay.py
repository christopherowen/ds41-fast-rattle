"""Host checks for the conservative attribution of zero-hit local steps."""
from collections import defaultdict
from itertools import product
import unittest

from tp2_copy_replay import Hit, audit_inputs, audit_steps, fallback, feedback_bounds, local_pairs, skeleton_bounds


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


def pair(pos, match, accepted):
    def proposal(k):
        return Hit("case", pos, 0, "exact", match, (9,) * k, min(accepted, k))
    return proposal(5), proposal(8)


def counts(steps, rows, accepted, zero=0):
    return dict(steps=steps, draft_rows=rows, accepted=accepted, zero=zero)


class FeedbackTest(unittest.TestCase):
    def test_caps_must_share_the_same_prefix_and_start(self):
        a, b = pair(2, 8, 7)
        self.assertEqual(local_pairs([a], [b])["case"], [(a, b)])
        for low in ([], [a, a], [hit(2, 5, 2, "exact")], [pair(2, 8, 4)[0]]):
            with self.subTest(low=low), self.assertRaises(ValueError):
                local_pairs(low, [b])

    def test_first_start_and_adjacent_copy_force_actual_cap(self):
        # The first copy must be short. Its five hits force a long second copy.
        pairs = [pair(1, 10, 5), pair(7, 8, 7)]
        result = feedback_bounds(pairs, counts(2, 13, 12), 30)
        self.assertEqual(result[True, 8]["changed"], (0, 0))
        self.assertEqual(result[True, 16]["delta_rows"], (-3, -3))
        self.assertEqual(result[True, 16]["delta_accepted"], (-2, -2))
        for invalid in (counts(1, 5, 5), counts(2, 10, 10), counts(2, 16, 12)):
            with self.assertRaisesRegex(ValueError, "ordered"):
                feedback_bounds(pairs, invalid, 30)

    def test_overlapping_copies_cannot_both_be_chosen(self):
        with self.assertRaisesRegex(ValueError, "ordered"):
            feedback_bounds([pair(2, 6, 5), pair(4, 8, 1)], counts(2, 10, 6), 30)

    def test_preserve_last_exact_hit_through_structural_copy_and_gap(self):
        structural = hit(9, 2)
        pairs = [pair(1, 7, 5), (structural, structural), pair(10, 16, 8)]
        result = feedback_bounds(pairs, counts(3, 12, 10, 1), 30)
        self.assertEqual(result[False, 16]["changed"], (0, 0))
        self.assertEqual(result[True, 16]["delta_rows"], (3, 3))
        self.assertEqual(result[True, 16]["delta_accepted"], (3, 3))

    def test_bounds_and_joint_balance_match_brute_force_across_unknown_gaps(self):
        pairs = [pair(2, 4, 0), pair(13, 9, 7), pair(24, 16, 8),
                 pair(35, 7, 5), pair(46, 16, 0)]
        cases = defaultdict(list)
        for trial in product((None, 0, 1), repeat=len(pairs)):
            full = False
            steps = rows = accepted = zero = dr = da = 0
            for choice, (low, high) in zip(trial, pairs):
                if choice is None:
                    continue
                original = high if choice else low
                steps += 1
                rows += original.count
                accepted += original.accepted
                zero += original.accepted == 0
                alternative = high if full and original.match >= 8 else low
                dr += alternative.count - original.count
                da += alternative.accepted - original.accepted
                full = original.accepted == original.count
            cases[steps, rows, accepted, zero].append((dr, da, 30 * da - 9.55 * dr))
        for key, changes in cases.items():
            result = feedback_bounds(pairs, counts(*key), 30)[True, 8]
            for label, values in zip(("delta_rows", "delta_accepted", "balance@9.55"), zip(*changes)):
                lo, hi = result[label]
                self.assertAlmostEqual(lo, min(values))
                self.assertAlmostEqual(hi, max(values))


class AuditStepsTest(unittest.TestCase):
    def setUp(self):
        # A complete two-row neural+SAM hit at 1 arms cap 8 at 4.
        # The structural failure there restores cap 5 at 5.
        self.records = {"case": dict(
            tokens=[9] * 12, chains=dict(refill=1, refill_hits=1),
            sources=dict(neural=dict(counts(2, 4, 3), emitted=5),
                         local=dict(counts(3, 11, 2, 2), emitted=5),
                         direct=dict(counts(1, 0, 0, 1), emitted=1)))}
        self.steps = {"case": [
            dict(start=1, raw=3, kept=1, checked=2, accepted=2),
            dict(start=9, raw=1, kept=1, checked=2, accepted=1),
        ]}
        literal = hit(6, 3, 2, "exact")
        self.hits = {
            "base5": [hit(4, 5), hit(5), literal],
            "base8": [hit(4, 6), hit(5, 6)],
            "exact8": [hit(4, 5, 1, "corpus")],
            "exact5": [literal],
        }

    def replay(self):
        return audit_steps(self.records, self.steps, self.hits)

    def test_observed_caps_and_branch_specific_replacements(self):
        result = self.replay()
        self.assertEqual(result["all"]["steps"], 6)
        self.assertEqual(result["skeleton"], dict(steps=2, rows=8, accepted=0, zero=2))
        self.assertEqual(result["exact"]["accepted"], 2)
        self.assertEqual(result["reroute"], dict(corpus=1, dspark=1))
        self.assertEqual(result["replacement"], dict(rows=5, accepted=1))
        self.assertEqual(result["cut"], dict(steps=1, rows=1, accepted=1))
        self.assertEqual(result["full"], dict(steps=1, rows=1, accepted=0))

    def test_zero_checked_preserves_prior_cap(self):
        self.steps["case"].insert(1, dict(start=4, raw=2, kept=0, checked=0, accepted=0))
        self.hits["base8"] = [hit(5, 6)]
        self.hits["exact8"] = []
        self.records["case"]["sources"].update(
            neural=dict(counts(3, 4, 3, 1), emitted=6), local=dict(counts(2, 9, 2, 1), emitted=4))
        self.assertEqual(self.replay()["skeleton"]["rows"], 6)

    def test_stale_or_partial_trace_fails(self):
        self.steps["case"][1]["start"] = 8
        with self.assertRaisesRegex(ValueError, "gap"):
            self.replay()
        self.steps["case"][1]["start"] = 4
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.replay()
        self.steps["case"][1]["start"] = 9
        self.records["case"]["sources"]["local"]["zero"] -= 1
        with self.assertRaisesRegex(ValueError, "local counters"):
            self.replay()
        self.records["case"]["sources"]["local"]["zero"] += 1
        self.records["case"]["chains"]["refill_hits"] = 0
        with self.assertRaisesRegex(ValueError, "refill"):
            self.replay()

    def test_requires_controls_and_matching_combined_rank_zero_log(self):
        control = ("TP2_STEP_CONFIG rank=0 strict_copy=false exact_sam=false priced_tail=false "
                   "tree=false chain=true replay=None speedbench_eos=false stream_prices=true "
                   "dead_rows=true prices_v019=false input_fnv64=abcd")
        lines = [control,
                 "BENCH_RESULT preset=sb30_case fixed_k=false dead_rows=true corpus=1/0 sam_chained=0 dead_pruned=0",
                 "TP2_CHAINS name=sb30_case steps=1 raw=1 kept=1 cuts=0 extra=0 hits=0 extra_hits=0",
                 "TP2_C1_AUDIT name=sb30_case start=1 raw=1 kept=1 checked=1 accepted=0 matched=0 "
                 "alternate=0 continuation=0 hot=1 cold=0 proxy_us=0 draft_us=1 step_us=10 sure=65536 "
                 "seen=65000 second=12 curve=legacy world=2 renewal_tps_x1000=45000 "
                 "p_cold_q16=1311 calibrated_q16=65536"]
        records = {"sb30_case": dict(input_id="abcd", sources=dict(neural={}, corpus=dict(steps=1)),
                                      chains=dict(raw=1, kept=1, extra=0))}
        self.assertIn("sb30_case", audit_inputs(lines, records))
        for bad in (lines[1:], lines[:-1], [control] + lines,
                    [control.replace("abcd", "0123")] + lines[1:],
                    [control.replace("rank=0", "rank=1")] + lines[1:],
                    [control.replace("priced_tail=false", "priced_tail=true")] + lines[1:],
                    [control.replace("exact_sam=false", "exact_sam=true")] + lines[1:],
                    [control.replace("prices_v019=false", "prices_v019=true")] + lines[1:]):
            with self.subTest(bad=bad[:1]), self.assertRaises(ValueError):
                audit_inputs(bad, records)
