import io
import unittest
from contextlib import redirect_stdout
from tp2_c1_report import break_even, candidates, parse, priced_k, report_break_even, summary, token_costs


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.line = ("TP2_C1_AUDIT name=code start=1 raw=3 kept=1 checked=2 accepted=2 "
                     "matched=3 alternate=0 continuation=0 hot=620 cold=10 proxy_us=15000 "
                     "draft_us=4800 step_us=76000 sure=65000,24000,31000 seen=2,2,2 second=-1,-1,-1")
        self.totals = "TP2_CHAINS name=code steps=1 raw=3 kept=1 hits=1 cuts=1 extra=1 extra_hits=1"
        self.result = "BENCH_RESULT world_size=2 concurrency=1 preset=code decode_steps=10 decode_s=0.3"

    def test_reject_eos_censored_transcripts(self):
        for marker in ("TP2_STEP_CONFIG speedbench_eos=true", "BENCH_RESULT length_policy=eos"):
            with self.assertRaisesRegex(ValueError, "censors"):
                parse([self.line, self.totals, marker])

    def test_copy_recovery_does_not_count_as_lost(self):
        stats = summary(parse([self.line, self.totals])["code"])
        self.assertEqual((stats["cut"], stats["cut_correct"], stats["lost"]), (2, 2, 1))

    def test_prices_match_controller_fixture_and_saturate_at_both_ends(self):
        self.assertEqual(priced_k(2, "legacy", 42000, 6554, [47186]*5), 5)
        self.assertEqual(priced_k(2, "tp2_v019", 42000, 6554, [47186]*5), 3)
        # At 62.5 tokens/s × 2ms/row, 8192/65536 is a tie. Keep the shorter prefix.
        self.assertEqual(priced_k(2, "legacy", 62500, 0, [8192]), 0)
        self.assertEqual(priced_k(2, "legacy", 62500, 0, [8193]), 1)
        self.assertEqual(priced_k(2, "legacy", 1, 0, [655]), 0)
        self.assertEqual(priced_k(2, "legacy", 500000, 0, [32769]), 1)
        self.assertEqual(priced_k(2, "legacy", 42000, 65536, [27000]), 1)
        self.assertEqual(priced_k(2, "tp2_v019", 20000, 65536, [32768]), 1)

    def test_pricing_check_uses_the_neural_prefix_before_chain_extension(self):
        trace = (" curve=tp2_v019 world=2 renewal_tps_x1000=42000 p_cold_q16=6554"
                 " calibrated_q16=65000,24000,31000")
        step = parse([self.line + trace, self.totals])["code"][0]
        self.assertEqual((step["kept"], step["checked"], step["calibrated_q16"][-1]), (1, 2, 31000))
        self.assertEqual(parse([self.line, self.totals])["code"][0]["curve"], "unrecorded")
        self.assertEqual(parse([self.line + " curve=dead_rows", self.totals])["code"][0]["curve"], "dead_rows")
        for bad in (trace.replace("tp2_v019", "legacy"), trace.replace(" world=2", ""),
                    trace.replace("24000", "-1"), trace.replace("31000", "65537"),
                    trace.replace("42000", "-1"), trace.replace("p_cold_q16=6554", "p_cold_q16=-2"),
                    trace.replace("curve=tp2_v019", ""), " curve=disabled"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse([self.line + bad, self.totals])

    def test_break_even_excludes_copied_tails_and_unavailable_confidence(self):
        cases = parse([self.line, self.totals])
        cases["code"].append(cases["code"][0] | dict(checked=1, accepted=1, sure=[65536, -1, 1]))
        counts, stats = break_even(cases, {"code": 30})
        self.assertEqual(counts, {"mixed": 1, "no_sure": 1})
        self.assertFalse(stats)

    def test_shorter_cut_pays_for_every_lost_emission(self):
        # Four steps shorten by one row each. One of those rows was correct.
        steps = [dict(kept=3, checked=3, accepted=i, matched=i, sure=[65536, 65536, 0])
                 for i in (0, 1, 2, 3)]
        cases = {"code": steps}
        costs = token_costs([self.result], cases)
        self.assertEqual(costs, {"code": 30})
        counts, stats = break_even(cases, costs)
        self.assertEqual(counts["eligible"], 4)
        self.assertEqual(stats["ratio"], stats["cap2"])
        self.assertEqual(stats["cap2"], dict(changed=4, saved=4, added=0, lost=1, gained=0, replacement_ms=30))
        out = io.StringIO()
        with redirect_stdout(out):
            report_break_even(cases, costs, (5, 10))
        self.assertIn("break_even_ms_per_row=7.500 balance@5=-10.00 balance@10=+10.00", out.getvalue())
        self.assertIn("break_even_ms_per_row=n/a", out.getvalue())

    def test_longer_cut_only_credits_matches_and_uses_each_case_cost(self):
        step = dict(kept=0, checked=0, accepted=0, matched=1, sure=[65536, 65536])
        cases = {"code": [step], "prose": [step | dict(matched=2)]}
        _, stats = break_even(cases, {"code": 20, "prose": 40})
        self.assertEqual(stats["full"], dict(changed=2, saved=0, added=4, lost=0, gained=3, replacement_ms=-100))
        self.assertEqual(stats["full"], stats["reach>0.29"])
        self.assertEqual(stats["cap2"]["changed"], 0)

    def test_reach_is_cumulative_and_can_prune_to_zero(self):
        policies = dict(candidates(3, [32768] * 3))
        self.assertEqual([policies[f"reach>{x}"] for x in (0.12, 0.24, 0.29)], [3, 2, 1])
        self.assertEqual(dict(candidates(3, [0, 65536, 65536]))["ratio"], 0)

    def test_break_even_requires_one_valid_timing_per_case(self):
        cases = parse([self.line, self.totals])
        for lines in ([], [self.result]*2, [self.result.replace("0.3", "nan")],
                      [self.result.replace("10", "2")], [self.result + " emitted_tokens=9"],
                      [self.result.replace("concurrency=1", "concurrency=2")]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                token_costs(lines, cases)

    def test_sibling_at_the_first_rejected_row(self):
        line = self.line.replace("accepted=2 matched=3 alternate=0", "accepted=0 matched=0 alternate=2")
        row = parse([line, self.totals.replace("hits=1", "hits=0")])["code"]
        self.assertEqual(summary(row)["alt2"], 1)
        self.assertEqual(summary(row)["rejected"], 1)

    def test_incomplete_or_inconsistent_log_is_rejected(self):
        for bad in ([self.line], [self.totals], [self.line, self.line, self.totals],
                    [self.line.replace("65000", "65537"), self.totals],
                    [self.line.replace("matched=3", "matched=0"), self.totals],
                    [self.line.replace("sure=", "sure=1,"), self.totals],
                    [self.line, self.totals.replace("kept=1", "kept=2")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)
