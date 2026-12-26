import unittest

from tp2_natural import FNV, N, batch, compare, report, trim


class NaturalText(unittest.TestCase):
    def setUp(self):
        def bench(name):
            return (f"BENCH_RESULT world_size=2 concurrency=1 preset=pf_{name} warmup_rounds=0 prefill_len=32768 "
                    "prefill_s=5.0941 prefill_tok_s=6432.54 warmup_steps=0 decode_steps=7 length_policy=fixed "
                    "spec_k=0 emitted_tokens=7 tokens=[3, 4, 11, 10, 1, 2, 2, 8]")
        self.lines = [f"TP2_STEP_CONFIG rank=0 input_fnv64={FNV}", bench("austen_00"), bench("melville_01"),
                      "SPEC_EXACT_VS_K0 PASS (65/65 tokens bit-exact) name=golden_exact",
                      "BENCH_RESULT world_size=2 preset=golden_exact"]

    def test_clipping_preserves_template_and_exact_length(self):
        row = [0, 128803] + list(range(N)) + [128804, 128822]
        self.assertEqual(trim(row), row[:N - 2] + row[-2:])
        for bad in [row[1:], row[:-1], row[:2] + row[-2:]]:
            with self.assertRaises(ValueError):
                trim(bad)
        with self.assertRaises(ValueError):
            batch([row, row])

    def test_output_order_and_exactness(self):
        baseline = report(self.lines)
        self.assertEqual(list(baseline), ["pf_austen_00", "pf_melville_01"])
        compare(baseline, report(self.lines))
        with self.assertRaisesRegex(ValueError, "pf_melville_01 first difference at token 2"):
            compare(baseline, report(self.lines[:2] + [self.lines[2].replace("11,", "18,")] + self.lines[3:]))
        for bad in (self.lines[1:], self.lines[:2], self.lines[:3], self.lines * 2,
                    self.lines[:1] + self.lines[1:3][::-1] + self.lines[3:]):
            with self.assertRaises(ValueError):
                report(bad)

    def test_fail_closed_on_bad_units_or_controls(self):
        for k, v in [(FNV, "unknown"), ("rank=0", "rank=1"), ("spec_k=0", "spec_k=8"), ("32768", "32767"),
                     ("warmup_rounds=0", "warmup_rounds=2"), ("6432.54", "nan"), ("5.0941", "4.0000"),
                     ("tokens=[3,", "tokens=[True,"), ("emitted_tokens=7", "emitted_tokens=6")]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                report([line.replace(k, v) for line in self.lines])

    def test_each_prompt_has_its_own_admission_and_executed_schedule(self):
        def pair(name, ok):
            mode = str(ok).lower()
            chunks = 1 if ok else 2
            return [
                f"TP2_PREFILL_ADMISSION rank=0 slot=0 start=0 local_mib=4500 min_mib={3975 if ok else 3845} "
                f"required_mib=3905 paired={mode}",
                *[f"TP2_PREFILL_TIMING rank=0 paired={mode}"] * chunks,
                f"PREFILL_BREAKDOWN preset=pf_{name} chunks={chunks}",
            ]
        seq = self.lines[:1] + pair("austen_00", True) + self.lines[1:2] + pair("melville_01", False) + self.lines[2:]
        a, b = report(seq).values()
        self.assertEqual(a[3], "paired min_mib=3975 required_mib=3905")
        self.assertEqual(b[3], "fallback min_mib=3845 required_mib=3905")
        for old, new in [("3975", "3800"), ("chunks=2", "chunks=1"),
                         ("TIMING rank=0 paired=true", "TIMING rank=0 paired=false")]:
            with self.assertRaises(ValueError):
                report([line.replace(old, new) for line in seq])
