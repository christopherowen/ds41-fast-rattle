"""Generated records model both peers without replay probes."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

from tp2_step_trace import compare, parse


def log(rank=0):
    return [
        f"TP2_STEP_CONFIG rank={rank} input_fnv64=76584d691c87f690 warmup_fnv64=cbf29ce484222325 speedbench_eos=false",
        f"[tp2_paging r{rank}] lockstep residency agreed: total_slots=11527 digest=0xb8fddd15c72ded6c",
        f"TP2_STEP_TRACE rank={rank} name=case step=0 timed=false start=1 end=3 source=Local proposed=3 rows=4 "
        "accepted=1 prior_cold_q16=8 inputs=0000000000000001 winners=0000000000000002 hot=400 cold=15 loan=137 "
        "pf_hits=1 resumed_bytes=0 nvme_us=550",
        f"TP2_STEP_TRACE rank={rank} name=case step=1 timed=true start=3 end=4 source=Neural proposed=5 rows=3 "
        "accepted=0 prior_cold_q16=16 inputs=0000000000000041 winners=0000000000000042 hot=333 cold=7 loan=137 "
        "pf_hits=0 resumed_bytes=524288 nvme_us=210",
        f"TP2_STEP_TRACE_END rank={rank} name=case steps=2 ids=1,2,3,2578",
        f"TP2_STEP_TRACE_END rank={rank} name=eos steps=0 ids=99",
    ]


class StepTrace(unittest.TestCase):
    def compare(self, right):
        with redirect_stdout(StringIO()) as out:
            result = compare(parse(log()), parse(right))
        return result, out.getvalue()

    def test_raw_neural_count_is_local_to_the_proposer(self):
        for source in ("Neural", "Tree"):
            a, b = log(), log(1)
            a[3] = a[3].replace("Neural", source)
            b[3] = b[3].replace("Neural", source).replace("proposed=5", "proposed=0")
            with redirect_stdout(StringIO()):
                for left, right in ((a, b), (b, a)):
                    self.assertNotIn("proposal", compare(parse(left), parse(right)))
            b[2] = b[2].replace("proposed=3", "proposed=0")
            with redirect_stdout(StringIO()):
                self.assertIn("start=1", compare(parse(a), parse(b))["proposal"])
        for rank, length in [(0, 0), (1, 4)]:
            right = log(rank)
            right[3] = right[3].replace("proposed=5", f"proposed={length}")
            self.assertIn("start=3", self.compare(right)[0]["proposal"])

    def test_reports_cache_and_local_winner_before_first_changed_id(self):
        right = log(1)
        right[2] = right[2].replace("cold=15", "cold=14").replace("pf_hits=1", "pf_hits=0")
        right[3] = right[3].replace("0042", "0044")
        right[4] = right[4].replace("2578", "30397")
        first, out = self.compare(right)
        self.assertEqual(first["cache"], "case start=1 cold=15/14")
        self.assertIn("start=1", first["prefetch"])
        self.assertIn("start=3", first["local_winners"])
        self.assertEqual(first["output"], "case index=3 id=2578/30397")
        self.assertIn("rows=3", first["right_context"])
        self.assertIn("equal_input_steps=2 matched_id_prefix=3", out)

    def test_stops_at_different_inputs_and_keeps_actual_id_comparison(self):
        right = log()
        right[2] = right[2].replace("rows=4", "rows=3").replace("hot=400", "hot=321")
        right[3] = right[3].replace("0042", "0044")
        right[5] = right[5].replace("ids=99", "ids=98")
        first, out = self.compare(right)
        self.assertEqual(first["verify_input"], "case start=1 rows=4/3")
        self.assertNotIn("cache", first)
        self.assertNotIn("local_winners", first)
        self.assertEqual(first["right_context"], "prefill")
        self.assertIn("matched_id_prefix=4", out)

    def test_replay_prefix_time_noise_and_different_residency(self):
        right = log(1)[:-1]
        right[1] = right[1].replace("11527", "11526")
        right[2] = right[2].replace("nvme_us=550", "nvme_us=4")
        first, out = self.compare(right)
        self.assertFalse(first)
        self.assertIn("common_cases=1 cases=2/1", out)
        self.assertIn("residency total_slots=11527/11526", out)

    def test_reject_partial_mixed_and_unmatched(self):
        for lines in [log()[:4], log()[1:], log() + log(), log()[:3] + log()[4:],
                      log()[:2] + log(1)[2:], log() + log()[5:]]:
            with self.assertRaises(ValueError):
                parse(lines)
        for k, old, new in [(0, "76584", "76585"), (0, "eos=false", "eos=true"),
                            (2, "start=1", "start=2"), (3, "end=4", "end=5"),
                            (3, "proposed=5", "proposed=-1"), (4, "steps=2", "steps=3")]:
            right = log()
            right[k] = right[k].replace(old, new)
            with self.assertRaises(ValueError):
                self.compare(right)
