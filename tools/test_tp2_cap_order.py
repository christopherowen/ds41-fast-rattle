"""Offline TP2 capacity curve, isolation and wire format checks."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import tp2_cap_order as caps
from tp2_route_report import EXPERTS, LAYERS, Frame, Layer


def frame(eid, resident=0):
    bit = 1 << eid
    return Frame(1, 1, (Layer(310, 17, resident, bit, bit & ~resident),) * LAYERS)


class CapProfile(unittest.TestCase):
    def test_independent_profiles_finish_before_validation_trace_is_opened(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "source"
            data.touch()
            held = Path(directory) / "validation"
            training = {"builtin": [frame(3)]}
            def fit(exe, groups, *, support):
                self.assertEqual(groups, training)
                self.assertTrue(support)
                held.touch()
                return b"capdata1", b"order"
            argv = ["test", str(data), "--builtin", str(data), str(data), "--support", "--balance",
                    "--total-slots", "11564", "--loans", "243", "--validate-quick", str(held), str(data)]
            with (patch("sys.argv", argv), patch.object(caps, "parse", return_value=[]),
                  patch.object(caps, "read_groups", return_value=(training, {"builtin": 128})),
                  patch.object(caps, "fit", side_effect=fit), patch.object(caps.replay, "build", return_value="exe"),
                  patch.object(caps.replay, "verified"), patch.object(caps.replay, "manifest",
                     return_value={"quick": ("code", [24, 27])}),
                  patch.object(caps, "quick_groups", return_value={"quick": [frame(8)]}),
                  patch.object(caps, "evaluate") as run, redirect_stdout(StringIO())):
                caps.main()
                self.assertTrue(run.call_args.args[1].balance)
                self.assertEqual(run.call_args.args[2:], ({"quick": [frame(8)]}, {"quick": 2}, b"capdata1", b"order"))

    def test_coverage_counts_distinct_runs_then_balances_equal_margins(self):
        def visit(n):
            mask = (1 << n) - 1
            return Layer(310, 0, 0, mask, mask)

        layers = [visit(caps.FLOOR)] * LAYERS
        layers[7], layers[3] = visit(caps.FLOOR + 1), visit(caps.FLOOR + 2)
        first = Frame(1, 1, tuple(layers))
        layers[3] = visit(caps.FLOOR)
        second = Frame(2, 1, tuple(layers))
        visits = [[first] * 50, [second]]
        steps = caps.support_priority(visits)
        self.assertEqual(steps[:5], [7, 3, 3, 0, 1])
        self.assertEqual(steps, caps.support_priority([[first], [second]]))
        with patch.object(caps, "invoke", side_effect=AssertionError):
            profile, _ = caps.fit(None, dict(enumerate(visits)), support=True)
        self.assertEqual(profile, caps.encode(steps, 2, 51))

    def test_builtin_checks_overlap_before_training_and_uses_requested_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "rank0"
            log.write_text("verified launch\n")
            ids = Path(directory) / "ids"
            args = SimpleNamespace(builtin=(log, ids), quick=None, seed=41)
            frames, scored = [frame(8)], {"scored": ("code", [29])}
            expected = ({"synthetic": frames}, {"synthetic": 128})
            with patch.object(caps.replay, "verified", return_value=b"scored") as verify, \
                    patch.object(caps.replay, "manifest", return_value=scored), \
                    patch("tp2_calibration.builtin_groups", return_value=expected) as validate:
                self.assertEqual(caps.read_groups(frames, args), expected)
                verify.assert_called_once_with(ids, caps.replay.IDS_SHA)
                validate.assert_called_once_with(frames, ["verified launch"], scored, seed=41)
                validate.side_effect = ValueError("overlap")
                with self.assertRaisesRegex(ValueError, "overlap"):
                    caps.read_groups(frames, args)

    def test_rank_by_marginal_gain_and_reduce_nonconvex_noise(self):
        grid = {n: [0] * LAYERS for n in caps.GRID}
        # Layer 7 costs 32, 31, 0. Its two blocks together save 2 per slot,
        # before layer 3's 1.5 per slot. The first alone saves only 1/8.
        grid[192][7], grid[200][7], grid[192][3] = 32, 31, 12
        steps = caps.priority(grid)
        self.assertEqual(steps[:24], [7] * 16 + [3] * 8)
        self.assertEqual(steps, caps.priority(dict(reversed(list(grid.items())))))
        data = caps.encode(steps, 10, 15)
        self.assertEqual(struct.unpack("<8sII", data[:16]), (b"TP2CAP01", 10, 15))
        self.assertEqual(len(data), 7704)
        for broken in [steps[:-1], steps[:-1] + [44], [0] * len(steps)]:
            with self.assertRaises(ValueError):
                caps.encode(broken, 1, 1)
        with self.assertRaises(ValueError):
            caps.priority({192: [2] * LAYERS})

    def test_two_directions_ignore_held_routes_residency_and_prefill(self):
        groups = {i: [frame(i + 1)] for i in range(4)}
        for reverse in [False, True]:
            training, held = caps.split(groups, 2, reverse)
            self.assertEqual(list(training), [2, 3] if reverse else [0, 1])
            changed = {i: [frame(383)] if i in held else [frame(i + 1, 1 << (i + 1))] for i in groups}
            altered, _ = caps.split(changed, 2, reverse)
            with patch.object(caps, "invoke", return_value=json.dumps([0] * LAYERS)) as fake:
                result = caps.fit(None, training)
                calls = fake.call_args_list.copy()
                fake.reset_mock()
                self.assertEqual(result, caps.fit(None, altered))
                self.assertEqual(calls, fake.call_args_list)
                self.assertEqual([call.args[-1] for call in calls], [c * LAYERS for c in caps.GRID])
            self.assertEqual(caps.fit(None, training, support=True), caps.fit(None, altered, support=True))
        for n, rev in [(-1, False), (4, False), (0, True)]:
            with self.assertRaises(ValueError):
                caps.split(groups, n, rev)

    def test_rust_consumes_python_order_and_rejects_corruption(self):
        caps.replay.BUILD.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=caps.replay.BUILD) as directory:
            exe = caps.replay.build(Path(directory))
            profile, order = caps.fit(exe, {0: [frame(7)]})
            payload = order + caps.active_only([[frame(7)]])
            self.assertEqual(caps.invoke(exe, "calibrated", profile + payload, 11564, 243), b"0 0 0\n")
            self.assertEqual(caps.invoke(exe, "coverage", profile + payload, 11564, 243), b"0 0 0\n")
            damaged = bytearray(profile)
            damaged[-10] ^= 1
            with self.assertRaises(subprocess.CalledProcessError):
                caps.invoke(exe, "calibrated", damaged + payload, 11564, 243)


if __name__ == "__main__":
    unittest.main()
