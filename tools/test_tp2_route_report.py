"""Run python3 -B -m unittest discover -s tools -p test_tp2_route_report.py."""
from contextlib import redirect_stdout
from functools import lru_cache
from itertools import combinations
from io import BytesIO, StringIO
from random import Random
from struct import pack
import unittest

from tp2_quick_report import manifest
from tp2_route_report import Frame, Layer, analyze, boundary, entry_costs, parse, quick_groups, quick_report, report, room, simulate


def mask(ids):
    return sum(1 << x for x in ids)


def record(cap=2, resident=(0, 1), active=(1, 383), cold=(383,), reserved=0, us=32):
    return pack("<HHI", cap, reserved, us) + b"".join(
        mask(s).to_bytes(48, "little") for s in (resident, active, cold))


def frame(index=3, rows=1, first=None, flags=0):
    return pack("<QII", index, rows, flags) + (first or record()) + record()*39


def trace(*bodies, count=None, flags=0):
    n = len(bodies) if count is None else count
    return b"TP2RTE01" + b"".join(bodies) + pack("<QII", 0, n, flags)


def visit(index, residents, actives, cap=2, rows=1):
    r, a = mask(residents), mask(actives)
    x = Layer(cap, 100 if a & ~r else 0, r, a, a & ~r)
    hot = Layer(8, 0, 1, 1, 0)
    return Frame(index, rows, (x,) + (hot,)*39)


class QuickTrace(unittest.TestCase):
    def setUp(self):
        self.cases = manifest(b"code|0,23\n" * 30)
        self.frames = []
        self.lines = ["TP2_STEP_CONFIG rank=0 input_fnv64=a7d3f35e2a20a0c5"]
        index = 1
        for name in [*self.cases, "golden_exact", "k0"]:
            self.lines.append(f"[tp2_paging] pass#{index} rows=2 doorbell=0 loan=0")
            steps = 64 if name in ("golden_exact", "k0") else 53
            if name != "k0":
                self.lines.append(f"BENCH_RESULT preset={name} world_size=2 concurrency=1 prefill_len=2 "
                                  f"warmup_steps=0 spec_k=8 decode_steps={64 if steps == 64 else 159} "
                                  f"verify_batches={steps} per_stream_tok_s=33 avg_hot_experts=40 "
                                  f"avg_cold_experts=0 nvme_ms_mean=0 draft_ms_mean=6 tokens={[2]*160}")
            self.frames.extend(visit(index + j + 1, (0, 1), (1,)) for j in range(steps))
            index += 1 + steps
        self.lines.extend(["SPEC_EXACT_VS_K0 PASS (65/65 tokens bit-exact)",
                           "SPEEDBENCH_30_SUMMARY source=file prompts=30 spec_exact=PASS warmup_steps=0 decode_steps=159",
                           f"TP2_ROUTE_TRACE rank=0 frames={len(self.frames)}"])

    def test_complete_quick_excludes_both_golden_passes(self):
        groups = quick_groups(self.frames, self.lines, self.cases)
        self.assertEqual(list(groups), list(self.cases))
        output = StringIO()
        with redirect_stdout(output):
            quick_report(groups)
        self.assertIn("case=all steps=1590 cold=0 entry_absent=0", output.getvalue())

    def test_independent_boot_trace_matches_rust_inputs_and_excludes_sentinels(self):
        from tp2_calibration import builtin_cases, builtin_groups, check_overlap
        cases, digest = builtin_cases(128, 42)
        self.assertEqual(digest, "41004d567c536db5")
        self.assertEqual(builtin_cases(200, (1 << 64) - 1)[1], "c8be9808c43000c2")
        text = "\n".join(self.lines).replace("a7d3f35e2a20a0c5", digest).replace("source=file", "source=synthetic")
        for i, (source, name) in enumerate(zip(self.cases, cases)):
            text = text.replace(source, name)
            text = text.replace("rows=2 doorbell", "rows=128 doorbell", 1)
            text = text.replace("prefill_len=2 ", "prefill_len=128 ", 1)
        scored = {"held": ("code", [0, 42] * 24)}
        with redirect_stdout(StringIO()):
            groups, lengths = builtin_groups(self.frames, text.splitlines(), scored)
        self.assertEqual(set(lengths.values()), {128})
        self.assertEqual(list(groups), list(cases))
        self.assertEqual(sum(map(len, groups.values())), 1590)
        with self.assertRaisesRegex(ValueError, "input ID mismatch"):
            builtin_groups(self.frames, text.splitlines(), scored, 43)
        with self.assertRaisesRegex(ValueError, "source"):
            builtin_groups(self.frames, text.replace("source=synthetic", "source=file").splitlines(), scored)
        with self.assertRaisesRegex(ValueError, "24-token span"):
            check_overlap(cases, {"held": ("prose", [9] + cases["sb30_prose_01"][1][3:27])})
        with self.assertRaisesRegex(ValueError, "short prompt"):
            check_overlap(cases, {"held": ("code", cases["sb30_code_00"][1][:10])})

    def test_trace_rejects_unmatched_log_or_truncated_sentinel(self):
        text = "\n".join(self.lines)
        for source, replacement in [
            ("pass#1 ", "pass#2 "), ("rank=0", "rank=1"), ("frames=1718", "frames=1717"),
            ("rows=2", "rows=3"), ("verify_batches=53", "verify_batches=52"),
            ("avg_hot_experts=40", "avg_hot_experts=40.1"), ("avg_cold_experts=0", "avg_cold_experts=0.1"),
            ("nvme_ms_mean=0", "nvme_ms_mean=0.01"), ("input_fnv64", "no_id"),
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                quick_groups(self.frames, text.replace(source, replacement, 1).splitlines(), self.cases)
        with self.assertRaisesRegex(ValueError, "golden_k0"):
            quick_groups(self.frames[:-1], text.replace("frames=1718", "frames=1717").splitlines(), self.cases)
        self.frames[-1] = self.frames[-1]._replace(rows=2)
        with self.assertRaisesRegex(ValueError, "golden K0"):
            quick_groups(self.frames, self.lines, self.cases)

    def test_first_absences_exclude_evicted_entry_residents_and_repeated_misses(self):
        cases = {"a": [visit(1, (0, 1), (2,)), visit(2, (0, 2), (1,)), visit(3, (0, 1), (2,))],
                 "b": [visit(5, (2, 3), (3,))]}
        stats = dict(entry_costs(cases))
        self.assertEqual([stats["a"][k] for k in ("cold", "entry_absent", "other", "single_us")], [3, 1, 2, 300])
        self.assertEqual((stats["b"]["new_min"], stats["b"]["new_used_min"]), (1, 1))
        cases["a"][1] = visit(2, (2, 3), (1,))
        with self.assertRaisesRegex(ValueError, "discontinuous admission"):
            list(entry_costs(cases))


def optimum(initial, cap, demands):
    """Enumerate every feasible survivor set, independent of eviction order."""
    @lru_cache(None)
    def best(i, cache):
        if i == len(demands):
            return 0
        active = demands[i]
        old = cache - active
        remaining = min(cap - len(active), len(old))
        return len(active - cache) + min(
            best(i+1, active.union(keep)) for keep in combinations(old, remaining))
    return best(0, initial)


class WireTest(unittest.TestCase):
    def test_little_endian_and_pass_gaps(self):
        data = trace(frame(3), frame(9, 48, record(384, range(384), (383,), ())))
        f, g = parse(BytesIO(data))
        self.assertEqual((f.index, f.rows, len(f.layers)), (3, 1, 40))
        self.assertEqual(f.layers[0], Layer(2, 32, 3, (1 << 383) + 2, 1 << 383))
        self.assertEqual(g.layers[0].resident.bit_count(), 384)
        total, _, _ = analyze([f, g])
        self.assertEqual(total["gap"], 40)
        self.assertEqual(total["nvme_us"], 80 * 32)
        self.assertEqual(total["cold_nvme_us"], 79 * 32)

    def test_bad_headers_footer_and_truncation(self):
        good = trace(frame())
        for data in (b"", b"TP2RTE02" + good[8:], good[:12], good[:24], good[:-17], good[:-1],
                     good + b"x", trace(frame(), count=2), trace(frame(), flags=1),
                     trace(frame(rows=0)), trace(frame(rows=49)), trace(frame(flags=1)),
                     trace(frame(), frame()), trace(frame(5), frame(4))):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                parse(BytesIO(data))

    def test_bad_payloads(self):
        for kw in (dict(cap=0), dict(cap=385), dict(cap=1), dict(reserved=1),
                   dict(active=(), cold=()), dict(active=range(7), cold=range(2, 7)),
                   dict(cold=()), dict(cold=(1, 383)), dict(cold=(10,))):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "pass 3 layer 0"):
                parse(BytesIO(trace(frame(first=record(**kw)))))


class PolicyTest(unittest.TestCase):
    def test_exact_min_matches_exhaustive_solver(self):
        rng = Random(2026)
        for _ in range(200):
            cap = rng.randint(1, 4)
            initial = frozenset(rng.sample(range(6), rng.randint(0, cap)))
            demands = [frozenset(rng.sample(range(6), rng.randint(1, cap))) for _ in range(8)]
            models = list(simulate(mask(initial), cap, list(map(mask, demands)), (0, 1, 2)))
            for i in range(3):
                actual = sum(m[i][0] for m in models)
                self.assertEqual(actual, optimum(initial, cap+i, demands))
                self.assertLessEqual(actual, sum(m[i][1] for m in models))

    def test_pins_and_empty_extra_slots(self):
        # Pins 0,2 must stay for the entire first pass. A sequential policy
        # could incorrectly evict 0 when 2 enters and save the second miss.
        models = list(simulate(3, 2, [5, 2, 1]))
        self.assertEqual(models[0], [(1, 1), (1, 1), (1, 1)])
        self.assertEqual(models[1], [(1, 1), (0, 0), (0, 0)])
        self.assertEqual(models[2], [(0, 1), (0, 0), (0, 0)])

    def test_continuity_and_external_changes(self):
        start = visit(1, [0, 1], [2])
        for nxt, why in ((visit(2, [0, 2], [1]), None),
                         (visit(3, [0, 2], [2]), "gap"),
                         (visit(2, [2, 1], [3], 3), "capacity"),
                         (visit(2, [2, 3], [1]), "external_add"),
                         (visit(2, [0, 1], [1]), "lost_pin"),
                         (visit(2, [2], [0]), "external_drop")):
            with self.subTest(reason=why):
                self.assertEqual(boundary(start, nxt, 0), why)
                _, stats, _ = analyze([start, nxt])
                self.assertEqual(stats[0]["segments"], 1 + bool(why))
                self.assertEqual(stats[1]["segments"], 1 + (why == "gap"))

    def test_seen_repeated_reuse_and_room(self):
        # Expert 0 starts resident, 2 misses twice and 0 misses once.
        seq = [visit(1, [0, 1], [2]), visit(2, [1, 2], [2]),
               visit(3, [1, 2], [0], rows=2), visit(4, [0, 1], [2])]
        total, layers, rows = analyze(seq)
        s = layers[0]
        self.assertEqual((s["first"], s["repeat"], s["seen"]), (2, 1, 1))
        self.assertEqual((s["reuse1"], s["reuse2"], s["reuse8"], s["censored8"]), (1, 1, 1, 2))
        self.assertEqual((total["cold"], total["min0"], room(total)), (3, 1, 2))
        self.assertEqual((rows[1]["passes"], rows[1]["cold"], rows[2]["cold"]), (3, 2, 1))
        self.assertEqual((total["rows"], total["visits"], total["nvme_us"]), (5, 160, 300))
        out = StringIO()
        with redirect_stdout(out):
            report(seq)
        self.assertIn("observed-MIN L0=2", out.getvalue())

    def test_overflow_and_gap_do_not_leak_reuse_or_model_state(self):
        seq = [visit(1, [0, 1], [2]), visit(2, [1, 2], [2, 3, 4]),
               visit(3, [0, 1], [2]), visit(7, [0, 1], [2])]
        total, layers, rows = analyze(seq)
        self.assertEqual((total["overflow"], total["excluded_cold"]), (1, 2))
        self.assertEqual((total["modeled"], total["cold"], total["min0"]), (3, 5, 3))
        self.assertEqual((layers[0]["segments"], layers[0]["after_overflow"]), (3, 1))
        self.assertEqual((rows[1]["reuse8"], total["censored8"], total["repeat"]), (0, 3, 0))

    def test_reuse_windows_count_each_missed_id_once(self):
        seq = [visit(1, [], [0, 1, 2, 3], cap=4)]
        for i, eid in enumerate((0, 1, 1, 2, 2, 2, 2, 3), 2):
            seq.append(visit(i, range(4), [eid], cap=4))
        total, _, _ = analyze(seq)
        self.assertEqual([total[f"reuse{w}"] for w in (1, 2, 4, 8)], [1, 2, 3, 4])
        self.assertEqual(total["censored8"], 0)

    def test_extra_capacity_changes_only_future_misses(self):
        # A two-ID cache must obey every mandatory pin. With eight additional
        # initially empty slots this segment needs just three compulsory loads.
        seq = [visit(1, [], [0, 1]), visit(2, [0, 1], [2]),
               visit(3, [0, 2], [0, 1]), visit(4, [0, 1], [2])]
        total, _, _ = analyze(seq)
        self.assertEqual([total[k] for k in ("cold", "min0", "min8", "min16")], [5, 5, 3, 3])
        self.assertEqual(total["lru8"], 3)
