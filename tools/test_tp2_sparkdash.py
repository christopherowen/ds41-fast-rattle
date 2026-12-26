import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import uuid

import tp2_sparkdash as sd


class SparkDashInputs(unittest.TestCase):
    def test_salts(self):
        salts = [sd.salt(0, 0, i) for i in range(len(sd.PLAN))]
        self.assertEqual(salts[0], "abb8dcaf-5891-42c2-bfd3-8ca9bba66805")
        self.assertTrue(all(uuid.UUID(s).version == 4 for s in salts))
        self.assertEqual(len(set(salts)), 11)
        self.assertNotIn(sd.salt(1, 0, 0), salts)
        self.assertNotIn(sd.salt(0, 1, 0), salts)

    def test_filler_js_uint32_and_rounding(self):
        # Indices generated with JS Math.imul. Six reserved chars round to
        # two tokens and ten to three, unlike Python's round-to-even at 2.5.
        words = list(map(str, range(66)))
        expected = " 26 24 7 56 65 17 14 32 33 33"
        for header, target in [("12345", 12), ("123456789", 13)]:
            template = words, "${salt}", "!"
            self.assertEqual(sd.prompt(template, target, header), header + expected + "!")
        self.assertEqual(sd.prompt(template, 16, "a" * 100), "a" * 100 + " 26!")

    def test_request(self):
        body = json.loads(sd.request("sample"))
        self.assertEqual(body["messages"], [{"role": "user", "content": "sample"}])
        self.assertEqual(body["max_tokens"], 8)
        self.assertEqual(body["chat_template_kwargs"],
                         dict(enable_thinking=False, thinking=False, thinking_mode="disabled"))

    @unittest.skipUnless(os.environ.get("SPARKDASH_CHECKOUT"), "set SPARKDASH_CHECKOUT for pinned JS fixture")
    def test_default_requests_match_javascript(self):
        template = sd.load_template(Path(os.environ["SPARKDASH_CHECKOUT"]))
        bodies = "".join(sd.request(sd.prompt(template, n, sd.salt(0, 0, i))) + "\n"
                         for i, (_, n) in enumerate(sd.PLAN))
        self.assertEqual(hashlib.sha256(bodies.encode()).hexdigest(), sd.DEFAULT_REQUEST_SHA)

    def test_batch_order_individual_ids_and_guardrails(self):
        rows = [[0, 128803, i, 128804, 128822] for i in range(11)]
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            dest = Path(temp) / "out"
            for bad in (rows[:-1], rows + rows[:1], [[0, 128803, True, 128804, 128822]] + rows[1:],
                        rows[:-1] + [[0, 128803, 128804, 128821]]):
                with self.assertRaises(ValueError):
                    sd.write_batch(dest, bad, 1, 0)
            with self.assertRaisesRegex(ValueError, "unexpected default"):
                sd.write_batch(dest, rows, 0, 0)
            self.assertFalse(dest.exists())
            sd.write_batch(dest, rows, 1, 0)
            lines = (dest / "batch.ids").read_text().splitlines(keepends=True)
            labels = ["sdwarm"] * 2 + ["sdcal"] * 3 + ["sd8k"] * 3 + ["sd32k"] * 3
            for i, (line, label) in enumerate(zip(lines, labels, strict=True)):
                raw = (dest / f"{label}_{i:02}.ids").read_text()
                self.assertEqual(raw, f"0,128803,{i},128804,128822\n")
                self.assertEqual(line, label + "|" + raw)
            with self.assertRaises(FileExistsError):
                sd.write_batch(dest, rows, 1, 0)


class SparkDashReport(unittest.TestCase):
    def setUp(self):
        self.lines = []
        times = [1, 1, 1, 1, 1, 1, 3, 2, 6, 4, 5]
        for i, ((name, _), n, seconds) in enumerate(zip(sd.PLAN, sd.DEFAULT_COUNTS, times, strict=True)):
            self.lines.append(f"BENCH_RESULT world_size=2 concurrency=1 preset=pf_{name}_{i:02} "
                              f"prefill_len={n} prefill_s={seconds} prefill_tok_s={n / seconds:.2f}")

    def test_batch_id_requires_identical_tokens_and_counts(self):
        ids = "".join(f"{label}|" + "0," * (n - 1) + "1\n"
                      for (label, _), n in zip(sd.PLAN, sd.DEFAULT_COUNTS, strict=True)).encode()
        config = "TP2_STEP_CONFIG input_fnv64=" + sd.input_fnv64(sd.labeled_prompts(ids))
        self.assertEqual(sd.report([config] + self.lines, ids), sd.report(self.lines))
        with self.assertRaisesRegex(ValueError, "input ID"):
            sd.report(self.lines, ids)
        with self.assertRaisesRegex(ValueError, "input ID"):
            sd.report([config] + self.lines, ids.replace(b"|0,", b"|2,", 1))
        with self.assertRaisesRegex(ValueError, "input length"):
            sd.report([config, self.lines[0].replace("529", "530")] + self.lines[1:], ids)

    def test_medians_exclude_calibration_and_golden(self):
        result = sd.report(self.lines + ["BENCH_RESULT preset=golden_exact prefill_len=6"])
        self.assertEqual(result, {"sd8k": (2000, 4104.5), "sd32k": (5000, 6557)})

    def test_missing_duplicate_truncated_invalid_and_wrong_run(self):
        for bad in (self.lines[1:], self.lines[:-1], self.lines + self.lines, self.lines[::-1]):
            with self.assertRaises(ValueError):
                sd.report(bad)
        for old, new in (("concurrency=1", "concurrency=2"), ("world_size=2", "world_size=1"),
                         ("32785", "32768"), ("prefill_s=5", "prefill_s=nan"),
                         ("prefill_tok_s=6557.00", "prefill_tok_s=0")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                sd.report(self.lines[:-1] + [self.lines[-1].replace(old, new)])


if __name__ == "__main__":
    unittest.main()
