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

    def test_input_id_rejects_same_length_token_change_and_peer_skew(self):
        config = "TP2_STEP_CONFIG rank=0 input_fnv64=a7d3f35e2a20a0c5"
        lines = [config] + self.lines
        self.assertEqual(read_run(lines, self.cases)["sb30_code_00"]["input_id"], "a7d3f35e2a20a0c5")
        self.assertIsNone(read_run(self.lines, self.cases)["sb30_code_00"]["input_id"])
        with self.assertRaisesRegex(ValueError, "input ID mismatch"):
            read_run(lines, manifest(b"code|0,23\n" * 29 + b"code|0,24\n"))
        with self.assertRaisesRegex(ValueError, "input ID mismatch"):
            read_run(lines + ["TP2_STEP_CONFIG rank=1 input_fnv64=0000000000000000"], self.cases)

    def eos_run(self, first=None, k=8):
        lines = ["TP2_STEP_CONFIG rank=0 speedbench_eos=true"]
        total = 0
        for i, line in enumerate(self.lines[:30]):
            tokens = first if i == 0 and first is not None else [2] * 160
            n = len(tokens) - 1
            total += n
            steps = n if not k else (n + 2) // 3
            fields = (f"spec_k={k} decode_steps={n} decode_limit=159 length_policy=eos verify_batches={steps} "
                      f"accepted_drafts={n - steps} emitted_tokens={n} accepted_per_step={(n-steps)/max(1, steps):.2f} "
                      f"emitted_per_step={n/max(1, steps):.2f} per_stream_tok_s={33.25 if n else 0}")
            lines.append(line.split("spec_k=")[0] + fields + " avg_hot_experts=780 avg_cold_experts=12 "
                         f"nvme_ms_mean=18 draft_ms_mean=6 tokens={tokens}")
        lines.extend([self.lines[-2], self.lines[-1] + f" length_policy=eos emitted_tokens={total} "
                      f"eos_prompts={int(bool(first and first[-1] == 1))}"])
        return lines

    def test_quick_session_checks_request_order_prelude_prime_and_sentinels(self):
        raw = self.eos_run()
        lines = [raw[0] + " speedbench_session=true warmup_fnv64=32483392bbe67a0c input_fnv64=a7d3f35e2a20a0c5"]

        def emit(name, size, n):
            return f"TP2_QUICK_AUX name={name} prompt={size} limit={n} count={n} tokens={[2]*n}"

        lines.extend(emit(name, size, n) for name, size, n in [
            ("usage_probe", 42, 8), ("tools_probe", 2, 16), ("warm0", 42, 64),
            ("warm1", 43, 64), ("warm2", 3403, 64), ("long", 8266, 1)])
        for i in range(32):
            lines.extend([emit(f"prime_{i:02}", 2, 1),
                          raw[i + 1] if i < 30 else emit(f"sentinel_{i-30:02}", 2, 160)])
        lines.extend(["TP2_QUICK_SESSION transport=engine prefix_cache=false checks=PASS primes=32 measured=30 sentinels=2",
                      *raw[-2:]])
        session = read_run(lines, self.cases)
        with self.assertRaisesRegex(ValueError, "different Quick session"):
            compare(session, read_run(raw, self.cases))
        for i, field, replacement in [(0, "3248", "2248"), (6, "8266", "8200"), (7, "[2]", "[3]"),
                                      (9, "prime_01", "prime_00"), (70, "2]", "3]"), (71, "PASS", "FAIL")]:
            altered = lines.copy()
            altered[i] = altered[i].replace(field, replacement)
            with self.assertRaisesRegex(ValueError, "Quick session"):
                read_run(altered, self.cases)

    def test_eos_counts_actual_decode_tokens_and_agrees_with_k0(self):
        for first in ([2, 2, 2, 1], [1], [2] * 159 + [1]):
            with self.subTest(length=len(first)):
                run = read_run(self.eos_run(first), self.cases)
                compare(run, read_run(self.eos_run(first, k=0), self.cases))
                text = io.StringIO()
                with redirect_stdout(text):
                    report(run)
                self.assertIn(f"generated_ids={29*160+len(first)}", text.getvalue())
                self.assertIn(f"prompts_with_early_eos={int(len(first)<160)}", text.getvalue())
                self.assertIn("emitted/step=3.00 hot/tok=260.00", text.getvalue())
                self.assertIn("geomean=0.00" if len(first) == 1 else "geomean=33.25", text.getvalue())

    def test_eos_mismatch_including_strict_prefix_is_diagnosed(self):
        base = read_run(self.eos_run([2, 1]), self.cases)
        other = read_run(self.eos_run([2, 2, 1]), self.cases)
        with self.assertRaisesRegex(ValueError, "token 1.*lengths 2 vs 3.*replay 0"):
            compare(base, other)
        other["sb30_code_00"]["tokens"] = [2]
        with self.assertRaisesRegex(ValueError, "token 1.*1 vs end.*lengths 2 vs 1"):
            compare(base, other)
        with self.assertRaisesRegex(ValueError, "length policies"):
            compare(read_run(self.lines, self.cases), read_run(self.eos_run(), self.cases))

    def test_eos_boundaries_and_counts_fail_closed(self):
        for tokens in [[2, 2], [2, 1, 1], [1] + [2]*159, [129280, 1]]:
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                read_run(self.eos_run(tokens), self.cases)
        for old, new in [("speedbench_eos=true", "speedbench_eos=false"), ("decode_limit=159", "decode_limit=160"),
                         ("eos_prompts=1", "eos_prompts=0"), ("emitted_tokens=4614", "emitted_tokens=4615"),
                         ("length_policy=eos emitted_tokens=", "length_policy=fixed emitted_tokens="),
                         ("accepted_drafts=2 ", "accepted_drafts=1 ")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                read_run([line.replace(old, new) for line in self.eos_run([2, 2, 2, 1])], self.cases)

    def test_step_weighting_and_equal_outputs(self):
        run = read_run(self.lines, self.cases)
        compare(run, read_run(self.lines, self.cases))
        text = io.StringIO()
        with redirect_stdout(text):
            report(run)
        self.assertIn("all n=30 geomean=33.25 emitted/step=3.00 hot/tok=260.00 cold/tok=4.00", text.getvalue())
        self.assertIn("proxy_ms/tok=6.00 draft_ms/tok=2.00", text.getvalue())

    def test_acceptance_excludes_target_bonus(self):
        lines = [line.replace("spec_exact=", "golden_spec_exact=").replace(
            "verify_batches=53", "verify_batches=53 accepted_drafts=106 emitted_tokens=159 "
            "accepted_per_step=2.00 emitted_per_step=3.00") for line in self.lines]
        self.assertEqual(len(read_run(lines, self.cases)), 30)
        lines[0] = lines[0].replace("accepted_per_step=2", "accepted_per_step=3")
        with self.assertRaisesRegex(ValueError, "accepted vs emitted"):
            read_run(lines, self.cases)

    def test_proposal_counters_must_cover_all_cases_and_steps(self):
        counters = [f"TP2_PROPOSALS name={name} source=neural steps=53 draft_rows=212 "
                    "accepted=106 emitted=159 zero=4 rows_per_token=1.666 ms_per_token=21.5"
                    for name in self.cases]
        text = io.StringIO()
        with redirect_stdout(text):
            report(read_run(counters + self.lines, self.cases))
        self.assertIn("neural steps=1590 zero=120 zero_pct=7.5 accepted/step=2.00", text.getvalue())
        self.assertIn("emitted/step=3.00 rows/tok=1.67 ms/tok=21.50", text.getvalue())
        for invalid in [counters[1:], counters * 2,
                        [c.replace("zero=4", "zero=54") for c in counters],
                        [c.replace("steps=53", "steps=52") for c in counters]]:
            with self.assertRaises(ValueError):
                read_run(invalid + self.lines, self.cases)

    def test_greedy_baseline_needs_one_verify_per_token(self):
        greedy = [line.replace("spec_k=8", "spec_k=0") for line in self.lines]
        with self.assertRaises(ValueError):
            read_run(greedy, self.cases)
        greedy = [line.replace("batches=53", "batches=159") for line in greedy]
        compare(read_run(greedy, self.cases), read_run(self.lines, self.cases))

    def test_chain_hits_cannot_include_the_bonus_or_unissued_rows(self):
        proposals = [f"TP2_PROPOSALS name={name} source=neural steps=53 draft_rows=212 "
                     "accepted=106 emitted=159 zero=4 ms_per_token=21.5" for name in self.cases]
        counters = [f"TP2_CHAINS name={name} steps=53 raw=225 kept=189 hits=100 cuts=26 "
                    "extra=23 extra_hits=6 refill=12 refill_hits=2 same_first=7" for name in self.cases]
        text = io.StringIO()
        with redirect_stdout(text):
            report(read_run(proposals + counters + self.lines, self.cases))
        self.assertIn("tail hits/rows=180/690 after_cut=60/360 same_first=210", text.getvalue())
        for bad in [counters[1:], counters * 2,
                    [s.replace("hits=100", "hits=101") for s in counters],
                    [s.replace("refill_hits=2", "refill_hits=7") for s in counters],
                    [s.replace("extra=23", "extra=22") for s in counters]]:
            with self.assertRaises(ValueError):
                read_run(proposals + bad + self.lines, self.cases)

    def test_first_different_token(self):
        base = read_run(self.lines, self.cases)
        other = read_run(self.lines, self.cases)
        other["sb30_code_29"]["tokens"][159] = 0
        with self.assertRaisesRegex(ValueError, "sb30_code_29.*159"):
            compare(base, other)

    def test_all_divergent_prompts_report_replay_index(self):
        base = read_run(self.lines, self.cases)
        other = read_run(self.lines, self.cases)
        other["sb30_code_04"]["tokens"][83:85] = [3, 4]
        other["sb30_code_29"]["tokens"][0] = 5
        with self.assertRaisesRegex(ValueError, "3 different IDs across 2 prompts.*83.*replay 4.*replay 29"):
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
