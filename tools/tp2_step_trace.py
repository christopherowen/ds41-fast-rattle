#!/usr/bin/env python3
"""Locate the first C=1 divergence between two DS41_TP2_STEP_TRACE=1 logs.

Use two ranks of one run, or the same rank from repeated runs. Diagnostics
compare equal verify inputs only. A different SSD overlap is expected across
ranks. A changed local winner may come from a rejected speculative row.
Only rank zero computes the raw neural proposal count before pruning.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass
class Case:
    steps: list
    ids: tuple


@dataclass
class Run:
    config: dict
    cases: dict
    residency: dict


def fields(line):
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


NUMBERS = ("step", "start", "end", "proposed", "accepted", "rows", "prior_cold_q16",
           "hot", "cold", "loan", "pf_hits", "resumed_bytes", "nvme_us")


def parse(lines):
    config = residency = None
    current, steps, cases = None, [], {}
    for line in lines:
        if "TP2_STEP_CONFIG " in line:
            if config is not None:
                raise ValueError("expected one rank and one run per log")
            config = fields(line)
            for key in ("input_fnv64", "warmup_fnv64"):
                if not re.fullmatch("[0-9a-f]{16}", config[key]):
                    raise ValueError(f"bad {key}")
        elif "lockstep residency agreed:" in line:
            residency = fields(line)
        elif "TP2_STEP_TRACE " in line or "TP2_STEP_TRACE_END " in line:
            row = fields(line)
            name = row["name"]
            if config is None or config["rank"] != row["rank"]:
                raise ValueError(f"{name}: missing configuration or wrong rank")
            if name in cases or current not in (None, name):
                raise ValueError(f"{name}: duplicate or interleaved prompt")
            if "TP2_STEP_TRACE_END " in line:
                ids = tuple(map(int, row["ids"].split(",")))
                end = steps[-1]["end"] if steps else 1
                if len(ids) != end or int(row["steps"]) != len(steps) or min(ids) < 0:
                    raise ValueError(f"{name}: invalid step count or token coverage")
                cases[name] = Case(steps, ids)
                current, steps = None, []
                continue
            current = name
            for key in NUMBERS:
                row[key] = int(row[key])
            n = row["end"] - row["start"]
            if (min(row[k] for k in NUMBERS) < 0 or row["step"] != len(steps)
                    or row["start"] != (steps[-1]["end"] if steps else 1)
                    or not row["accepted"] <= n <= row["rows"] or n == 0
                    or row["timed"] not in ("true", "false")
                    or (steps and steps[-1]["timed"] == "true" and row["timed"] != "true")
                    or row["source"] not in ("Direct", "Local", "Corpus", "Neural", "Tree")
                    or not all(re.fullmatch("[0-9a-f]{16}", row[k]) for k in ("inputs", "winners"))):
                raise ValueError(f"{name}: invalid step {len(steps)}")
            steps.append(row)
    if steps or not cases:
        raise ValueError("missing or incomplete C=1 trace, set DS41_TP2_STEP_TRACE=1")
    return Run(config, cases, residency or {})


def context(case, i):
    if i == 0:
        return "prefill"
    for step in case.steps:
        if step["start"] <= i < step["end"]:
            return " ".join(f"{k}={step[k]}" for k in ("step", "start", "end", "source", "rows",
                            "accepted", "hot", "cold", "pf_hits", "resumed_bytes", "nvme_us"))
    return "ended"


def compare(a, b):
    for key in ("input_fnv64", "warmup_fnv64", "speedbench_eos"):
        if a.config[key] != b.config[key]:
            raise ValueError(f"{key} differs, use matched inputs and length policy")
    n = min(len(a.cases), len(b.cases))
    names = list(a.cases)[:n]
    if list(b.cases)[:n] != names:
        raise ValueError("case order differs")
    print(f"ranks={a.config['rank']}/{b.config['rank']} common_cases={n} "
          f"cases={len(a.cases)}/{len(b.cases)} input={a.config['input_fnv64']}")
    for kind, x, y in (("config", a.config, b.config), ("residency", a.residency, b.residency)):
        for k in sorted(set(x) | set(y)):
            if k != "rank" and x.get(k) != y.get(k):
                print(f"{kind} {k}={x.get(k)}/{y.get(k)}")
    first = {}
    comparable = matched = 0
    path_open = True
    for name in names:
        left, right = a.cases[name], b.cases[name]
        common = min(len(left.ids), len(right.ids))
        mismatch = next((i for i in range(common) if left.ids[i] != right.ids[i]), common)
        matched += mismatch
        if path_open and mismatch:
            for x, y in zip(left.steps, right.steps):
                if x["start"] > mismatch:
                    break
                where = f"{name} start={x['start']}"

                def changed(label, keys):
                    delta = [f"{k}={x[k]}/{y[k]}" for k in keys if x[k] != y[k]]
                    if delta:
                        first.setdefault(label, f"{where} " + " ".join(delta))
                    return bool(delta)

                changed("feedback", ["prior_cold_q16"])
                # The draft broadcast contains surviving tokens. The peer
                # reports zero for the rank-zero-only count before pruning.
                peer_zero = (x["rank"] != y["rank"] and x["source"] == y["source"]
                             and x["source"] in ("Neural", "Tree")
                             and any(r["rank"] == "1" and r["proposed"] == 0 for r in (x, y)))
                changed("proposal", ["source"] if peer_zero else ["source", "proposed"])
                if changed("verify_input", ["timed", "start", "rows", "inputs"]):
                    path_open = False
                    break
                comparable += 1
                changed("cache", ["hot", "cold", "loan"])
                changed("prefetch", ["pf_hits", "resumed_bytes"])
                changed("local_winners", ["winners"])
                if changed("commit", ["accepted", "end"]):
                    path_open = False
                    break
        if mismatch < max(len(left.ids), len(right.ids)):
            x = left.ids[mismatch] if mismatch < len(left.ids) else "ended"
            y = right.ids[mismatch] if mismatch < len(right.ids) else "ended"
            first["output"] = f"{name} index={mismatch} id={x}/{y}"
            first["left_context"] = context(left, mismatch)
            first["right_context"] = context(right, mismatch)
            break
    print(f"equal_input_steps={comparable} matched_id_prefix={matched}")
    for k in ("feedback", "proposal", "verify_input", "cache", "prefetch", "local_winners", "commit", "output"):
        print(f"first_{k}={first.get(k, 'none')}")
    if "output" in first:
        print("left", first["left_context"])
        print("right", first["right_context"])
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs=2)
    args = parser.parse_args()
    try:
        result = compare(*(parse(path.read_text().splitlines()) for path in args.logs))
    except (KeyError, ValueError, OSError) as e:
        parser.error(str(e))
    return int("output" in result)


if __name__ == "__main__":
    raise SystemExit(main())
