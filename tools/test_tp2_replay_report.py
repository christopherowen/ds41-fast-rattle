from contextlib import redirect_stdout
import io
import unittest

from tp2_replay_report import compare_replay, input_fnv64, manifest, read_replay, show_step


class ReplayReport(unittest.TestCase):
    def setUp(self):
        self.cases = manifest(b"code|0,23\n" * 4 + b"longctx|" + b"42," * 2735 + b"3\n")
        name = "sb30_longctx_04"
        self.greedy = [2] * 160
        self.spec = self.greedy.copy()
        self.spec[83:] = [4] * 77
        self.lines = [
            f"TP2_STEP_CONFIG rank=0 tree=false replay=Some(4) speedbench_eos=false input_fnv64={input_fnv64(self.cases.values())}",
            f"TP2_REPLAY_PEERS name={name} status=PASS spec=160 k0=160",
            f"TP2_REPLAY_IDS name={name} length_policy=fixed spec={self.spec} k0={self.greedy}",
            f"TP2_REPLAY_SCORES name={name} first_difference=57 common_inputs=83",
        ] + [f"TP2_REPLAY_STEP name={name} start={i} end_exclusive={i+3} source=Neural rows=6 accepted=2"
             for i in range(1, 160, 3)]

    def test_greedy_locates_first_difference_and_keeps_comparing(self):
        ids, steps, score = read_replay(self.lines, self.cases)
        buffer = io.StringIO()
        runs = [("A", dict(tokens=self.spec, policy="fixed")), ("B", dict(tokens=self.greedy, policy="fixed"))]
        with redirect_stdout(buffer):
            self.assertTrue(compare_replay(ids, steps, score, self.cases, runs))
        for detail in ["A differences=77 first_index=83", "input_position=2818", "row=1 rows=6",
                       "B matches greedy on 160 IDs", "score change input_position=2792"]:
            self.assertIn(detail, buffer.getvalue())
        self.assertEqual(show_step(0, steps, 2736), "prefill")

    def test_refuse_partial_wrong_rank_peer_or_history(self):
        for old, new in [("rank=0", "rank=1"), ("Some(4)", "Some(3)"), ("status=PASS", "status=MISMATCH"),
                         ("first_difference=57", "first_difference=84"), ("input_fnv64=", "input_fnv64=x"),
                         ("accepted=2", "accepted=3"), ("spec=160", "spec=159")]:
            with self.subTest(change=new), self.assertRaises(ValueError):
                read_replay([s.replace(old, new) for s in self.lines], self.cases)
        with self.assertRaises(ValueError):
            read_replay(self.lines[:-1], self.cases)
        with self.assertRaises(ValueError):
            read_replay(self.lines + self.lines, self.cases)

    def test_tree_positions_use_logical_offsets_and_scores_use_physical_rows(self):
        lines = [s.replace("tree=false", "tree=true") for s in self.lines]
        lines[4] = lines[4].replace("source=Neural", "source=Tree") + " row_map=0,4,5"
        _, steps, _ = read_replay(lines, self.cases)
        self.assertIn("input_position=2737 source=Tree batch_start=1 row=4 rows=6", show_step(2, steps, 2736))
        self.assertIn("row=0 rows=6", show_step(4, steps, 2736))
        for bad in ["", "1,2,3", "0,1", "0,1,6", "0,1,1", "0,4,3", "0,2,4", "0,x,3"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_replay([s.replace("0,4,5", bad) for s in lines], self.cases)
        for old, new in [("tree=true", "tree=false"), ("source=Tree", "source=Neural"), (" row_map=0,4,5", "")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                read_replay([s.replace(old, new) for s in lines], self.cases)

    def test_matching_tokens_and_scores(self):
        lines = [s.replace(str(self.spec), str(self.greedy)).replace("first_difference=57", "first_difference=none")
                  .replace("common_inputs=83", "common_inputs=159") for s in self.lines]
        args = read_replay(lines, self.cases)
        with redirect_stdout(io.StringIO()):
            self.assertFalse(compare_replay(*args, self.cases, []))
            with self.assertRaisesRegex(ValueError, "length policies"):
                compare_replay(*args, self.cases, [("eos", dict(tokens=self.greedy, policy="eos"))])
