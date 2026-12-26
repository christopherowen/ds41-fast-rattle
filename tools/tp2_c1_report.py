#!/usr/bin/env python3
"""Audit linear neural steps from a combined rank 0 DS41_TP2_C1_AUDIT=1 log.

The model is greedy. At a recorded prefix we can score discarded tokens up
to the first rejection, including tokens that were never sent to the target.
Changing that decision would change future step boundaries and expert traffic.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def vector(text, width):
    v = [int(x) for x in text.split(",")] if text else []
    if len(v) != width or any(x < -1 or x > 65536 for x in v):
        raise ValueError("bad Q16 vector")
    return v


def parse(lines):
    """Refuse partial traces, duplicate steps and inconsistent verifier counts."""
    by_case = defaultdict(list)
    chains = {}
    for line in lines:
        if "length_policy=eos" in line or "speedbench_eos=true" in line:
            raise ValueError("C1 cut audit needs fixed lengths because EOS censors the unverified suffix")
        marker = next((m for m in ("TP2_C1_AUDIT ", "TP2_CHAINS ") if m in line), None)
        if not marker:
            continue
        fields = dict(w.split("=", 1) for w in line.partition(marker)[2].split() if "=" in w)
        name = fields.pop("name")
        if marker == "TP2_CHAINS ":
            if name in chains:
                raise ValueError(f"duplicate case {name}")
            chains[name] = {k: int(v) for k, v in fields.items()}
            continue
        if "invalid" in fields:
            raise ValueError(f"invalid trace in {name}: {fields['invalid']}")
        vectors = {k: vector(fields.pop(k), int(fields["raw"])) for k in ("sure", "seen", "second")}
        s = {k: int(fields[k]) for k in (
            "start", "raw", "kept", "checked", "accepted", "matched", "alternate",
            "continuation", "hot", "cold", "proxy_us", "draft_us", "step_us")}
        k, a, hit = s["kept"], s["accepted"], s["matched"]
        if (min(s.values()) < 0 or not 0 < s["start"] or not k <= s["raw"] <= 8
                or not max(a, k) <= s["checked"] <= 8 or hit > s["raw"]
                or min(k, a) != min(k, hit) or s["alternate"] not in (0, 2, 3)
                or (s["alternate"] and hit == s["raw"])
                or (s["continuation"] and (hit or s["alternate"] != 2 or s["continuation"] > 2))
                or not s["step_us"] or s["draft_us"] > s["step_us"]):
            raise ValueError(f"inconsistent neural step in {name} at {s['start']}")
        by_case[name].append(s | vectors)
    if not by_case or set(by_case) != set(chains):
        raise ValueError("missing linear steps or TP2_CHAINS counters, use one rank 0 log with both streams")
    for name, steps in by_case.items():
        end = 0
        sums = Counter()
        for s in steps:
            if s["start"] < end:
                raise ValueError(f"duplicate or overlapping neural steps in {name}")
            k, a = s["kept"], s["accepted"]
            end = s["start"] + a + 1
            sums.update(steps=1, raw=s["raw"], kept=k, hits=min(k, a),
                        cuts=int(k < s["raw"]), extra=s["checked"] - k, extra_hits=max(a-k, 0))
        if any(chains[name].get(k) != v for k, v in sums.items()):
            raise ValueError(f"{name} differs from TP2_CHAINS")
    return by_case


def summary(steps):
    counts = Counter()
    for s in steps:
        raw, kept, hit, accepted = (s[k] for k in ("raw", "kept", "matched", "accepted"))
        counts.update(steps=1, raw=raw, kept=kept, cut=raw-kept, cut_correct=max(hit-kept, 0),
                      lost=max(hit-accepted, 0), gained=max(accepted-hit, 0),
                      rejected=kept-min(hit, kept), alt2=int(hit < kept and s["alternate"] == 2),
                      alt3=int(hit < kept and s["alternate"] == 3),
                      twins=s["continuation"] if hit < kept else 0)
    return counts


def confidence(steps, key, i):
    valid = [s[key][i] for s in steps if s[key][i] >= 0]
    return f"{mean(valid)/65536:.3f}" if valid else "n/a"


def report(cases, per_case=False):
    groups = defaultdict(list)
    for name, steps in cases.items():
        label = name[5:].rsplit("_", 1)[0] if name.startswith("sb30_") and not per_case else name
        groups[label].extend(steps)
    groups["all"] = [s for steps in cases.values() for s in steps]
    print("Observed neural decisions only. Lost and gained compare whole raw prefixes to actual accepted drafts.")
    for label, steps in groups.items():
        print(label, " ".join(f"{k}={v}" for k, v in summary(steps).items()))
    steps = groups["all"]
    for i in range(max(s["raw"] for s in steps)):
        offered = [s for s in steps if s["raw"] > i]
        reached = [s for s in offered if s["matched"] >= i]
        correct = sum(s["matched"] > i for s in reached)
        print(f"depth={i+1} offered={len(offered)} reached={len(reached)} correct={correct} "
              f"kept={sum(s['kept'] > i for s in offered)} "
              f"sure={confidence(reached, 'sure', i)} seen={confidence(reached, 'seen', i)} "
              f"second={confidence(reached, 'second', i)} alt2={sum(s['matched'] == i and s['alternate'] == 2 for s in reached)}")
    for k in sorted({s["checked"] for s in steps}):
        subset = [s for s in steps if s["checked"] == k]
        means = " ".join(f"{key}={mean(s[key] for s in subset):.2f}"
                         for key in ("accepted", "hot", "cold", "proxy_us", "draft_us", "step_us"))
        print(f"checked={k} n={len(subset)} {means}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--per-case", action="store_true")
    args = parser.parse_args()
    try:
        with args.log.open() as lines:
            report(parse(lines), args.per_case)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
