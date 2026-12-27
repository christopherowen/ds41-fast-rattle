#!/usr/bin/env python3
"""Choose TP2 resident experts from a separate, representative calibration run.

Collect DS41_TP2_ROUTE_TRACE on calibration requests with no benchmark overlap.
Pass its complete rank-0 file here. Supply --quick IDS LOG for a validated
Quick input, excluding both golden replays. --builtin LOG QUICK_IDS validates
the independent synthetic suite and checks the scored prompts for overlap.
Generic traces split at pass
index gaps, which can also indicate an unrecorded pass.

Only expert permutations and aggregate counts go into the profile. Use
DS41_TP2_BOOT_PROFILE=/path/to/file on both ranks. For repeatable measurements
keep a separate control without the profile and compare all output IDs.
With ranked boots and DS41_TP2_DECODE_SUPPORT=1, DS41_TP2_BOOT_PRIOR=1
adds up to 16 initial run credits to loaded experts in rank order. Credits
age with ordinary observations. Set these options on both ranks.
"""
import argparse
import os
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
from tp2_route_report import EXPERTS, LAYERS, parse, quick_groups

MAGIC = b"TP2HOT01"


def segments(frames):
    runs = []
    for frame in frames:
        if not runs or frame.index != runs[-1][-1].index + 1:
            runs.append([])
        runs[-1].append(frame)
    return runs


def indices(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def train(runs):
    """One vote per distinct run, then per step. No admission or I/O counters."""
    if not runs or not all(runs):
        raise ValueError("need nonempty training runs")
    orders = []
    for layer in range(LAYERS):
        support, uses = [0] * EXPERTS, [0] * EXPERTS
        for run in runs:
            union = 0
            for frame in run:
                active = frame.layers[layer].active
                union |= active
                for e in indices(active):
                    uses[e] += 1
            for e in indices(union):
                support[e] += 1
        orders.append(sorted(range(EXPERTS), key=lambda e: (-support[e], -uses[e], e)))
    return orders


def encode(orders, runs, frames):
    if len(orders) != LAYERS or not 1 <= runs <= frames <= 0xffffffff:
        raise ValueError("invalid TP2 boot geometry or counts")
    data = bytearray(struct.pack("<8sII", MAGIC, runs, frames))
    for at, ids in enumerate(orders):
        if sorted(ids) != list(range(EXPERTS)):
            raise ValueError(f"layer {at}: invalid expert permutation")
        data.extend(struct.pack(f"<{EXPERTS}H", *ids))
    digest = 0xcbf29ce484222325
    for byte in data:
        digest = ((digest ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    data.extend(struct.pack("<Q", digest))
    return bytes(data)


def fit(runs, holdout):
    if not 0 <= holdout < len(runs):
        raise ValueError("holdout must leave at least one calibration run")
    n = len(runs) - holdout
    earlier = runs[:n]
    return train(earlier), sum(map(len, earlier)), runs[n:]


def score(held, orders, cap):
    """Distinct nonresident experts per independent cold start, never timed."""
    if not 1 <= cap <= EXPERTS:
        raise ValueError("expected 1..384 resident experts per layer")
    identity = (1 << cap) - 1
    ranked = [sum(1 << eid for eid in row[:cap]) for row in orders]
    for run in held:
        active = [0] * LAYERS
        for frame in run:
            for layer, state in enumerate(frame.layers):
                active[layer] |= state.active
        yield tuple((sum((a & ~identity).bit_count() for a in active[i:j]),
                     sum((active[l] & ~ranked[l]).bit_count() for l in range(i, j)))
                    for i, j in ((0, 20), (20, 40)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--quick", nargs=2, type=Path, metavar=("IDS", "RANK0_LOG"))
    source.add_argument("--builtin", nargs=2, type=Path, metavar=("RANK0_LOG", "QUICK_IDS"))
    parser.add_argument("--seed", type=int, default=42, help="seed used by the synthetic input generator")
    parser.add_argument("--output", type=Path, help="write a new profile containing training data only")
    parser.add_argument("--holdout", type=int, default=0, help="reserve the last N runs for an independent check")
    parser.add_argument("--cap", type=int, default=256, help="uniform slots per layer for the optional comparison")
    args = parser.parse_args()
    try:
        with args.trace.open("rb") as stream:
            frames = parse(stream)
        if args.quick:
            from tp2_quick_report import IDS_SHA, manifest, verified
            ids, log = args.quick
            cases = manifest(verified(ids, IDS_SHA))
            runs = list(quick_groups(frames, log.read_text().splitlines(), cases).values())
        elif args.builtin:
            from tp2_calibration import builtin_groups
            from tp2_quick_report import IDS_SHA, manifest, verified
            log, ids = args.builtin
            groups, _ = builtin_groups(frames, log.read_text().splitlines(),
                                       manifest(verified(ids, IDS_SHA)), args.seed)
            runs = list(groups.values())
        else:
            runs = segments(frames)
        orders, count, held = fit(runs, args.holdout)
        trained = len(runs) - len(held)
        data = encode(orders, trained, count)
        print(f"train_runs={trained} frames={count} digest={int.from_bytes(data[-8:], 'little'):016x}")
        if held:
            result = list(score(held, orders, args.cap))
            print(f"held_runs={len(held)} cap={args.cap} distinct cold IDs per run, summed over independent starts")
            for j, label in enumerate(("L0-19", "L20-39")):
                totals = [sum(row[j][i] for row in result) for i in (0, 1)]
                print(f"{label} numeric={totals[0]} trained={totals[1]} "
                      f"fewer_in={sum(row[j][0] > row[j][1] for row in result)}/{len(held)}")
        if args.output:
            with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(data)
            print(f"profile={args.output} bytes={len(data)}")
    except (KeyError, OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
