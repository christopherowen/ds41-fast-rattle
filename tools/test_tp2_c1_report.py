import unittest
from tp2_c1_report import parse, summary


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.line = ("TP2_C1_AUDIT name=code start=1 raw=3 kept=1 checked=2 accepted=2 "
                     "matched=3 alternate=0 continuation=0 hot=620 cold=10 proxy_us=15000 "
                     "draft_us=4800 step_us=76000 sure=65000,24000,31000 seen=2,2,2 second=-1,-1,-1")
        self.totals = "TP2_CHAINS name=code steps=1 raw=3 kept=1 hits=1 cuts=1 extra=1 extra_hits=1"

    def test_reject_eos_censored_transcripts(self):
        for marker in ("TP2_STEP_CONFIG speedbench_eos=true", "BENCH_RESULT length_policy=eos"):
            with self.assertRaisesRegex(ValueError, "censors"):
                parse([self.line, self.totals, marker])

    def test_copy_recovery_does_not_count_as_lost(self):
        stats = summary(parse([self.line, self.totals])["code"])
        self.assertEqual((stats["cut"], stats["cut_correct"], stats["lost"]), (2, 2, 1))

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
