"""Run python3 -m unittest discover -s tools -p test_tp2_timing.py."""
import contextlib
import io
import unittest

from tp2_timing import report, samples


def line(rank=0, rows=6, captures=0, mode="eager=0 stamped=1", phases="moe_hot_ms=3 cold_wait_ms=1"):
    return (f"TP2_DECODE_TIMING rank={rank} rows={rows} captures={captures} kind=verify "
            f"total_ms=4 {mode} {phases} hot=72 proxy_us=3100")


class TimingTests(unittest.TestCase):
    def test_replays_skip_warmup_and_keep_per_rank_cases(self):
        lines = ["TP2_DECODE_CASE rank=0 name=seed phase=warmup", line(),
                 "TP2_DECODE_CASE rank=1 name=prose phase=measure", line(1, captures=1), line(1),
                 "TP2_DECODE_CASE rank=0 name=code phase=measure", line(),
                 "TP2_DECODE_CASE rank=0 name=code phase=k0", line(rows=1)]
        self.assertEqual(len(list(samples(lines, include_warmup=True))), 4)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            report(lines, 0)
        text = out.getvalue()
        self.assertIn("rank=0 verify_rows=6-1 case=code", text)
        self.assertIn("rank=1 kind=verify rows=6 case=prose", text)
        self.assertNotIn("rank=1 verify_rows", text)
        self.assertNotIn("seed", text)

    def test_paths_never_share_a_baseline(self):
        result = list(samples([line(mode=""), line(mode="eager=0"), line(mode="eager=1"), line()]))
        self.assertEqual([key[1] for key, _ in result], ["legacy", "segments", "eager", "stamps"])
        self.assertTrue(all(v["outside_cold_wait_ms"] == 3 for _, v in result))

    def test_projection_subtotals_do_not_count_twice(self):
        phases = "attn_qkv_ms=1 attn_wqb_ms=1 attn_window_ms=0.5 attn_woa_ms=0.25 attn_wob_ms=0.25 cold_wait_ms=1"
        _, values = next(samples([line(phases=phases)]))
        self.assertEqual(values["attn_ms"], 3)

    def test_corrupt_traces_are_rejected(self):
        for invalid in ["TP2_DECODE_TIMING failed reading clock", line(phases="clock_ms=nan"),
                        line(phases="clock_ms=3.9"), line(phases="clock_ms=5 gap_ms=-1")]:
            with self.assertRaises(ValueError):
                list(samples([invalid]))


if __name__ == "__main__":
    unittest.main()
