#!/usr/bin/env python3
"""Compare one fixed-length TP2 greedy replay with each saved Quick run.

python3 tools/tp2_replay_report.py QUICK.ids TARGET_R0.log BASE_R0.log OTHER_R0.log

Use combined rank 0 logs. A disagreement returns a failure status after all
comparisons. The greedy transcript is an oracle only for the replayed case.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

from tp2_quick_report import QUICK_CAP, manifest, read_run
from tp2_speedbench import IDS_SHA, input_fnv64, verified


def read_replay(lines, cases):
    entries = {}
    steps = []
    for line in lines:
        for key in ("STEP_CONFIG", "REPLAY_PEERS", "REPLAY_IDS", "REPLAY_STEP", "REPLAY_SCORES"):
            _, sep, text = line.partition(f"TP2_{key} ")
            if not sep:
                continue
            fields = dict(word.split("=", 1) for word in text.split() if "=" in word)
            if key == "REPLAY_STEP":
                steps.append(fields)
                break
            if key in entries:
                raise ValueError(f"duplicate {key}")
            if key == "REPLAY_IDS":
                ids = re.search(r" spec=(\[.*?\]) k0=(\[.*?\])\s*$", text)
                if not ids:
                    raise ValueError("expected complete speculative and greedy IDs")
                fields["spec"], fields["k0"] = map(json.loads, ids.groups())
            entries[key] = fields
            break
    cfg, peer, ids, scores = (entries[key] for key in ("STEP_CONFIG", "REPLAY_PEERS", "REPLAY_IDS", "REPLAY_SCORES"))
    name = ids["name"]
    if name not in cases or any(fields["name"] != name for fields in [peer, scores, *steps]):
        raise ValueError("replay target mismatch")
    if (cfg["rank"] != "0" or cfg["tree"] not in {"false", "true"} or cfg["speedbench_eos"] != "false"
            or cfg["replay"] != f"Some({list(cases).index(name)})" or ids["length_policy"] != "fixed"
            or cfg["input_fnv64"] != input_fnv64(cases.values())):
        raise ValueError("need matching Quick IDs and a fixed-length rank 0 replay")
    if peer["status"] != "PASS":
        raise ValueError("the peers disagree before broadcast")
    for path in ("spec", "k0"):
        tokens = ids[path]
        if (not isinstance(tokens, list) or len(tokens) != QUICK_CAP + 1 or int(peer[path]) != len(tokens)
                or any(type(t) is not int or not 0 <= t < 129280 for t in tokens)):
            raise ValueError(f"incomplete or invalid {path} output")
    first = next((i for i, (a, b) in enumerate(zip(ids["spec"], ids["k0"])) if a != b), None)
    common = min(QUICK_CAP, first if first is not None else QUICK_CAP)
    score_at = scores["first_difference"]
    if int(scores["common_inputs"]) != common or (score_at != "none" and not 1 <= int(score_at) <= common):
        raise ValueError("scores compared outside the common input prefix")
    cursor = 1
    for step in steps:
        start, end, rows, accepted = (int(step[k]) for k in ("start", "end_exclusive", "rows", "accepted"))
        if start != cursor or not 1 <= end - start <= rows or accepted != end - start - 1:
            raise ValueError(f"invalid replay step starting at {start}")
        if step["source"] == "Tree":
            if cfg["tree"] != "true" or "row_map" not in step:
                raise ValueError("tree replay needs a committed row map")
            # The anchor starts at row 0. A single winning sibling may
            # jump past the remaining primary and earlier siblings once.
            path = [int(row) for row in step["row_map"].split(",")]
            if (len(path) != end - start or path[0] != 0 or path[-1] >= rows
                    or any(a >= b for a, b in zip(path, path[1:]))
                    or sum(b != a + 1 for a, b in zip(path, path[1:])) > 1):
                raise ValueError(f"invalid tree row map starting at {start}")
        elif "row_map" in step:
            raise ValueError("unexpected row map for linear step")
        cursor = end
    if cursor != QUICK_CAP + 1:
        raise ValueError("step trace does not cover the answer")
    return ids, steps, score_at


def show_step(index, steps, prompt_length):
    if index == 0:
        return "prefill"
    step = next(s for s in steps if int(s["start"]) <= index < int(s["end_exclusive"]))
    offset = index - int(step["start"])
    row = int(step["row_map"].split(",")[offset]) if step["source"] == "Tree" else offset
    pos = prompt_length + index - 1
    return (f"input_position={pos} source={step['source']} batch_start={step['start']} "
            f"row={row} rows={step['rows']} accepted={step['accepted']}")


def compare_replay(ids, steps, score_at, cases, runs):
    name = ids["name"]
    length = len(cases[name][1])
    print(f"target={name} prompt={length} peer_winners=PASS first_score_change={score_at}")
    if score_at != "none":
        print("score change", show_step(int(score_at), steps, length))
    failed = False
    for label, case in [("replay_spec", dict(tokens=ids["spec"], policy="fixed")), *runs]:
        if case["policy"] != "fixed":
            raise ValueError("cannot compare different length policies")
        changes = [(i, x, y) for i, (x, y) in enumerate(zip(ids["k0"], case["tokens"], strict=True)) if x != y]
        if not changes:
            print(f"{label} matches greedy on {len(ids['k0'])} IDs")
        else:
            i, expected, actual = changes[0]
            print(f"{label} differences={len(changes)} first_index={i} greedy={expected} observed={actual} "
                  f"replay_context {show_step(i, steps, length)}")
            failed = True
    return failed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("quick", type=Path, nargs="*")
    args = parser.parse_args()
    try:
        cases = manifest(verified(args.ids, IDS_SHA))
        with args.replay.open() as lines:
            ids, steps, score_at = read_replay(lines, cases)
        runs = []
        for path in args.quick:
            with path.open() as lines:
                case = read_run(lines, cases)[ids["name"]]
            if case["input_id"] is None:
                print(f"{path} legacy input check limited to labels and lengths")
            runs.append((str(path), case))
        if compare_replay(ids, steps, score_at, cases, runs):
            raise SystemExit(1)
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
