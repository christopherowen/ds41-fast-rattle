"""Host-only tests with the production offload state, compiled once."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from random import Random
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from tp2_cold_replay import BUILD, build, compare, payload, run
from tp2_route_report import EXPERTS, LAYERS, Frame, Layer


def sample(i, resident, active):
    first = Layer(EXPERTS, 0, resident, active, active & ~resident)
    hot = Layer(EXPERTS, 0, 1, 1, 0)
    return Frame(i, 1, (first,) + (hot,) * (LAYERS - 1))


class ColdReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        BUILD.mkdir(parents=True, exist_ok=True)
        d = tempfile.TemporaryDirectory(dir=BUILD)
        cls.addClassCleanup(d.cleanup)
        cls.exe = build(Path(d.name))

    def setUp(self):
        self.args = SimpleNamespace(total_slots=LAYERS * (EXPERTS // 2), loans=0, ordered=False,
                                    profile="routed", smooth_ppm=0, seeding="none", holdout=1)
        # Only expert 1 is provably new. The second prompt's resident set
        # must not also erase the first prompt's demand admission of 383.
        self.groups = {"a": [sample(2, 1, 1 << 383)], "b": [sample(4, 3, (1 << 383) | 2)]}
        self.lengths = {"a": 50, "b": 50}

    def test_cache_carries_across_prompts_and_seeds_are_optional(self):
        data, _ = payload(self.groups, self.lengths)
        for enabled in (False, True):
            self.args.seeding = "none"
            self.assertEqual(run(self.exe, self.args, data, 2, enabled), [(1, 1, 0), (1, 1, 0)])
            self.args.seeding = "additions"
            self.assertEqual(run(self.exe, self.args, data, 2, enabled), [(1, 1, 0), (0, 0, 1)])
        with redirect_stdout(StringIO()) as out:
            compare(self.exe, self.args, self.groups, self.lengths)
        self.assertIn("held steps=1 observed=1 cold=0/0", out.getvalue())

    def test_repeat_seed_uses_production_length_gates(self):
        self.args.seeding = "additions"
        self.groups["b"] = [sample(4, (1 << 35) - 1, 2)]
        for rows, wanted in [(31, 0), (32, 16), (511, 16), (512, 32)]:
            data, _ = payload(self.groups, dict(self.lengths, b=rows))
            self.assertEqual(run(self.exe, self.args, data, 2, True)[1][2], wanted)

    def test_cold_start_uses_binary_profile_but_excludes_training_frames(self):
        self.groups["b"] = [sample(4, 3, 1 << 383)]
        for mode in ("default", "support"):
            self.args.compare_boot = mode
            with redirect_stdout(StringIO()) as out:
                compare(self.exe, self.args, self.groups, self.lengths)
            self.assertIn("held steps=1 observed=1 cold=1/0", out.getvalue())
            self.assertNotIn("earlier steps=", out.getvalue())

    def test_prior_pairs_both_start_with_trained_order(self):
        self.groups["b"] = [sample(4, 3, 1 << 383)]
        self.args.compare_boot = "prior"
        with redirect_stdout(StringIO()) as out:
            compare(self.exe, self.args, self.groups, self.lengths)
        self.assertIn("DS41_TP2_BOOT_PRIOR off/on", out.getvalue())
        self.assertIn("held steps=1 observed=1 cold=0/0", out.getvalue())
        with self.assertRaisesRegex(ValueError, "needs decode support"):
            run(self.exe, self.args, b"", 1, False, prior=True)

    def test_distinct_policies_and_loans_under_pressure(self):
        rng = Random(11)
        def mask():
            return sum(1 << e for e in rng.sample(range(EXPERTS), 6))
        groups = {i: [sample(i * 101 + j + 1, (1 << EXPERTS) - 1, mask()) for j in range(100)]
                  for i in range(6)}
        data, _ = payload(groups, {k: 512 for k in groups})
        self.args.loans = LAYERS
        self.args.ordered = True
        self.args.smooth_ppm = 1000000
        off, on = (run(self.exe, self.args, data, len(groups), enabled) for enabled in (False, True))
        self.assertNotEqual(off, on)
        self.assertEqual(off[0][2], 0)

    def test_rejects_incomplete_cases_and_infeasible_budgets(self):
        with self.assertRaisesRegex(ValueError, "no decode"):
            payload({"a": []}, self.lengths)
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            payload({"a": [sample(2, 1, 1), sample(3, 2, 2)]}, self.lengths)
        with self.assertRaisesRegex(ValueError, "invalid prompt length"):
            payload(self.groups, dict(self.lengths, b=0))
        self.args.holdout = len(self.groups)
        with self.assertRaisesRegex(ValueError, "held-out"):
            compare(self.exe, self.args, self.groups, self.lengths)
        args = [self.exe, str(self.args.total_slots), "0", "routed", "0", "false", "none"]
        data, _ = payload(self.groups, self.lengths)
        for slots, loans, wire in [(args[1], 0, data[:-1]), (args[1], 0, data + b"x"),
                                   (0, 0, data), (LAYERS * EXPERTS, 1, data)]:
            with self.subTest(slots=slots, loans=loans):
                result = subprocess.run([self.exe, str(slots), str(loans), *args[3:]], input=wire, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
