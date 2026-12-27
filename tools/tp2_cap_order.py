#!/usr/bin/env python3
"""Fit TP2 layer capacities using a separate representative route trace.

Use --output and optionally --boot-output to write new profiles. Set
DS41_TP2_CAP_ORDER=<output> on both ranks for tp2_bench. This enables
preclamp and preserves its total slots and staging floor. The matching
boot order uses DS41_TP2_BOOT_PROFILE, with DS41_TP2_DECODE_SUPPORT=1
and DS41_TP2_BOOT_PRIOR=1 for the default curve fit. With --support,
allocate by distinct-run coverage and leave DS41_TP2_BOOT_PRIOR off.
Both modes require DS41_TP2_PREFILL_CAPS off.

Use --builtin RANK0_LOG QUICK_IDS --seed 42 for validated independent
calibration. The scored IDs serve only to exclude overlapping inputs.
With --builtin, --validate-quick TRACE LOG opens a separate validation
trace only after both profile byte strings have been computed.
For an offline check, --holdout N with --total-slots and --loans compares
two fresh ranked boots with the same prior setting and ordered hits. --reverse
holds out the first N runs. Only training active masks enter either file.
With --builtin or diagnostic --quick IDS RANK0_LOG, prompt boundaries replace index gaps,
golden passes are excluded and a second comparison estimates prefill seeds
from observed additions. The estimates assume two uses per addition and
unpruned prompt lengths. No result estimates device time.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import tp2_boot_profile as boot
import tp2_cold_replay as replay
from tp2_route_report import EXPERTS, LAYERS, parse, quick_groups

FLOOR = 192
GRID = range(FLOOR, EXPERTS + 1, 8)


def split(groups, holdout, reverse):
    if not 0 <= holdout < len(groups) or (reverse and not holdout):
        raise ValueError("need at least one training run and a nonempty reverse holdout")
    items = list(groups.items())
    if reverse:
        return dict(items[holdout:]), dict(items[:holdout])
    at = len(items) - holdout
    return dict(items[:at]), dict(items[at:])


def active_only(runs):
    """Zero both the starting resident masks and every observed prefill delta."""
    blank = bytes(LAYERS * (EXPERTS // 8))
    data = bytearray(blank)
    for run in runs:
        if not run:
            raise ValueError("empty training or validation run")
        data.extend(struct.pack("<II", len(run), 1))
        data.extend(blank)
        for frame in run:
            if len(frame.layers) != LAYERS:
                raise ValueError("incomplete TP2 route frame")
            for layer in frame.layers:
                data.extend(layer.active.to_bytes(EXPERTS // 8, "little"))
    data.extend(struct.pack("<I", 0))
    return data


def priority(curves):
    """Rank marginal reads saved per slot from each lower convex envelope."""
    if (set(curves) != set(GRID) or any(len(c) != LAYERS or
            any(type(n) is not int or n < 0 for n in c) for c in curves.values())):
        raise ValueError("invalid TP2 calibration grid")
    steps = []
    for layer in range(LAYERS):
        left = FLOOR
        while left < EXPERTS:
            # Exact rational slopes. Prefer the longer run when collinear.
            gain, right = max((Fraction(curves[left][layer] - curves[r][layer], r - left), r)
                              for r in GRID if r > left)
            steps.extend((-gain, cap, layer) for cap in range(left + 1, right + 1))
            left = right
    return [layer for _, _, layer in sorted(steps)]


def encode(steps, runs, frames):
    counts = {i: EXPERTS - FLOOR for i in range(LAYERS)}
    if not (1 <= runs <= frames <= 0xffffffff and Counter(steps) == counts):
        raise ValueError("invalid TP2 capacity profile")
    data = struct.pack("<8sII", b"TP2CAP01", runs, frames) + bytes(steps)
    digest = 0xcbf29ce484222325
    for b in data:
        digest = ((digest ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return data + struct.pack("<Q", digest)


def invoke(exe, policy, data, total, loans=0, seed="none", *, balance=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
    env["DS41_TP2_DECODE_SUPPORT"] = "1"
    if balance:
        env["DS41_TP2_LOAN_BALANCE"] = "1"
    if seed == "additions":
        env["DS41_TP2_SHORT_SEED"] = "repeat"
    command = [exe, str(total), str(loans), "routed", "0", "true", seed, policy]
    return subprocess.run(command, env=env, input=data, stdout=subprocess.PIPE, check=True).stdout


def support_priority(runs):
    """The benefit of the next slot is its expert's distinct-run count.

    Among equally supported experts, fill the smallest layer first. Repeated
    steps break ties in the boot order but cannot inflate a layer's budget.
    """
    steps = []
    for layer in range(LAYERS):
        counts = [0] * EXPERTS
        for run in runs:
            union = 0
            for frame in run:
                union |= frame.layers[layer].active
            for eid in boot.indices(union):
                counts[eid] += 1
        counts.sort(reverse=True)
        steps.extend((-counts[i], i, layer) for i in range(FLOOR, EXPERTS))
    return [layer for _, _, layer in sorted(steps)]


def fit(exe, groups, *, support=False):
    runs = list(groups.values())
    frames = sum(map(len, runs))
    order = boot.encode(boot.train(runs), len(runs), frames)
    if support:
        return encode(support_priority(runs), len(runs), frames), order
    data = order + active_only(runs)
    curves = {cap: json.loads(invoke(exe, "curve", data, cap * LAYERS)) for cap in GRID}
    return encode(priority(curves), len(runs), frames), order


def evaluate(exe, args, held, lengths, caps, order):
    def compare(seed, data):
        def counts(mode, profile):
            output = invoke(exe, mode, profile + order + data, args.total_slots, args.loans, seed,
                            balance=args.balance)
            values = [tuple(map(int, line.split())) for line in output.splitlines()]
            if len(values) != len(held) or any(len(v) != 3 for v in values):
                raise ValueError("incomplete cap replay")
            return values

        before = counts("trained" if args.support else "prior", b"")
        after = counts("coverage" if args.support else "calibrated", caps)
        paired = zip(before, after)
        totals = ["/".join(str(sum(v[i] for v in group)) for group in (before, after)) for i in range(3)]
        print(f"held={len(held)} steps={sum(map(len, held.values()))} seeding={seed} "
              f"cold={totals[0]} miss_layers={totals[1]} seeds={totals[2]} "
              f"fewer_in={sum(a[0] > b[0] for a, b in paired)}/{len(held)}")

    compare("none", active_only(held.values()))
    if lengths is not None:
        compare("additions", replay.payload(held, lengths)[0])


def read_groups(frames, args):
    if args.builtin:
        from tp2_calibration import builtin_groups
        log, ids = args.builtin
        scored = replay.manifest(replay.verified(ids, replay.IDS_SHA))
        return builtin_groups(frames, log.read_text().splitlines(), scored, seed=args.seed)
    if args.quick:
        ids, log = args.quick
        cases = replay.manifest(replay.verified(ids, replay.IDS_SHA))
        groups = quick_groups(frames, log.read_text().splitlines(), cases)
        return groups, {k: len(tokens) for k, (_, tokens) in cases.items()}
    return dict(enumerate(boot.segments(frames))), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--quick", nargs=2, type=Path, metavar=("IDS", "RANK0_LOG"),
                        help="offline split diagnostics only")
    source.add_argument("--builtin", nargs=2, type=Path, metavar=("RANK0_LOG", "QUICK_IDS"))
    p.add_argument("--seed", type=int, default=42, help="built-in synthetic input seed")
    p.add_argument("--support", action="store_true", help="fit distinct-run coverage, evaluate without a boot prior")
    p.add_argument("--output", type=Path)
    p.add_argument("--boot-output", type=Path)
    test = p.add_mutually_exclusive_group()
    test.add_argument("--holdout", type=int, default=0)
    test.add_argument("--validate-quick", nargs=2, type=Path, metavar=("TRACE", "RANK0_LOG"))
    p.add_argument("--balance", action="store_true", help="enable loan balancing for both evaluation arms")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--total-slots", type=int)
    p.add_argument("--loans", type=int)
    args = p.parse_args()
    if args.quick and (args.output or args.boot_output):
        p.error("use independent calibration data to write profiles")
    if args.validate_quick and not args.builtin:
        p.error("--validate-quick requires --builtin calibration and pinned IDs")
    evaluate_held = args.holdout or args.validate_quick
    if evaluate_held and (args.total_slots is None or args.loans is None):
        p.error("holdout replay needs --total-slots and --loans")
    if not evaluate_held and args.balance:
        p.error("--balance requires a validation trace or holdout")
    if not args.output and not evaluate_held:
        p.error("specify --output, --validate-quick or --holdout")
    try:
        with args.trace.open("rb") as stream:
            frames = parse(stream)
        groups, lengths = read_groups(frames, args)
        training, held = split(groups, args.holdout, args.reverse)
        replay.BUILD.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=replay.BUILD) as path:
            exe = replay.build(Path(path)) if evaluate_held or not args.support else None
            caps, order = fit(exe, training, support=args.support)
            print(f"train_runs={len(training)} frames={sum(map(len, training.values()))} "
                  f"reverse={args.reverse} digest={int.from_bytes(caps[-8:], 'little'):016x}")
            if args.validate_quick:
                trace, log = args.validate_quick
                cases = replay.manifest(replay.verified(args.builtin[1], replay.IDS_SHA))
                with trace.open("rb") as stream:
                    held = quick_groups(parse(stream), log.read_text().splitlines(), cases)
                lengths = {k: len(tokens) for k, (_, tokens) in cases.items()}
            if held:
                pair = "trained/coverage" if args.support else "prior/calibrated"
                print(f"Fixed routes, {pair}, slots={args.total_slots} loans={args.loans} balance={args.balance}")
                evaluate(exe, args, held, lengths, caps, order)
        for path, data in [(args.output, caps), (args.boot_output, order)]:
            if path:
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                    stream.write(data)
                print(f"profile={path} bytes={len(data)}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
