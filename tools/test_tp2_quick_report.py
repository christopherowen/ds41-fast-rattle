"""Run python3 -m unittest discover -s tools -p 'test_tp2*.py'."""
from contextlib import redirect_stdout
import io
import unittest

from tp2_quick_report import compare, manifest, read_run, report


class QuickReport(unittest.TestCase):
    def setUp(self):
        self.cases = manifest(b"code|0,23\n" * 30)
        self.lines = [
            f"BENCH_RESULT preset={name} world_size=2 concurrency=1 prefill_len=2 warmup_steps=0 "
            f"spec_k=8 decode_steps=159 verify_batches=53 per_stream_tok_s=33.25 avg_hot_experts=780 "
            f"avg_cold_experts=12 nvme_ms_mean=18 draft_ms_mean=6 tokens={[2]*160}"
            for name in self.cases
        ] + ["SPEC_EXACT_VS_K0 PASS (65/65 tokens bit-exact)",
             "SPEEDBENCH_30_SUMMARY source=file prompts=30 spec_exact=PASS warmup_steps=0 decode_steps=159"]

    def test_step_weighting_and_equal_outputs(self):
        run = read_run(self.lines, self.cases)
        compare(run, read_run(self.lines, self.cases))
        text = io.StringIO()
        with redirect_stdout(text):
            report(run)
        self.assertIn("all n=30 geomean=33.25 emitted/step=3.00 hot/tok=260.00 cold/tok=4.00", text.getvalue())
        self.assertIn("proxy_ms/tok=6.00 draft_ms/tok=2.00", text.getvalue())

    def test_greedy_baseline_needs_one_verify_per_token(self):
        greedy = [line.replace("spec_k=8", "spec_k=0") for line in self.lines]
        with self.assertRaises(ValueError):
            read_run(greedy, self.cases)
        greedy = [line.replace("batches=53", "batches=159") for line in greedy]
        compare(read_run(greedy, self.cases), read_run(self.lines, self.cases))

    def test_first_different_token(self):
        base = read_run(self.lines, self.cases)
        other = read_run(self.lines, self.cases)
        other["sb30_code_29"]["tokens"][159] = 0
        with self.assertRaisesRegex(ValueError, "sb30_code_29.*159"):
            compare(base, other)

    def test_bad_run_rejected(self):
        for old, new in [("65/65", "64/65"), ("source=file", "source=synthetic"),
                         ("prefill_len=2", "prefill_len=3"), ("33.25", "nan"),
                         ("[2, 2", "[2"), ("verify_batches=53", "verify_batches=0")]:
            with self.assertRaises(ValueError):
                read_run([line.replace(old, new) for line in self.lines], self.cases)
        for lines in (self.lines[1:], self.lines + self.lines, self.lines[:-1]):
            with self.assertRaises(ValueError):
                read_run(lines, self.cases)
