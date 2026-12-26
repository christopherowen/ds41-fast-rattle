#!/usr/bin/env python3
"""Audit linear neural steps from a combined rank 0 DS41_TP2_C1_AUDIT=1 log.

The model is greedy. At a recorded prefix we can score discarded tokens up
to the first rejection, including tokens that were never sent to the target.
Changing that decision would change future step boundaries and expert traffic.
"""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


# A49 Quick30, prompt means weighted by verify batches. The fitted verify time
# was 38.31 + 5.44*K + 1.28*cold ms. With 138 more lookups/row and p=0.0232,
# the marginal cost at constant cold fraction is ~9.55 ms. CA80 gave ~10.1.
# These are associations across prompts, not measurements of individual rows.
ROW_MS = (5.44, 9.55, 10.1)


def vector(text, width):
    v = [int(x) for x in text.split(",")] if text else []
    if len(v) != width or any(x < -1 or x > 65536 for x in v):
        raise ValueError("bad Q16 vector")
    return v


def priced_k(world, curve, renewal_tps_x1000, p_cold_q16, calibrated_q16):
    """Independent integer replay of tree.rs select_stream_prices_k_with_curve."""
    q = 65536
    if world not in (1, 2, 3, 4) or curve not in ("legacy", "tp2_v019"):
        raise ValueError("unknown pricing world or curve")
    if (not 0 <= renewal_tps_x1000 < 2**64 or not 0 <= p_cold_q16 < 2**32
            or any(not 0 <= v <= q for v in calibrated_q16)):
        raise ValueError("invalid pricing inputs")
    rate = max(5000, min(250000, renewal_tps_x1000))
    if curve == "tp2_v019":
        if world != 2:
            raise ValueError("tp2_v019 requires TP2")
        p = min(p_cold_q16, q // 2)
        base = 21000 * 7 * (168 * q + 500 * p)
        row = 13870 * (245 * q + 2000 * p)
        divisor = 700 * q
    else:
        p = min(p_cold_q16, 26214)
        b, bc, r, rc = {
            1: (75000, 160000, 4500, 36000),
            2: (39000, 80000, 2000, 18000),
        }.get(world, (21000, 20000, 1900, 5000))
        base, row, divisor = b + bc * p // q, r + rc * p // q, 1
    reach = emit = q
    best, keep = None, 0
    for k in range(len(calibrated_q16) + 1):
        if k:
            reach = reach * calibrated_q16[k - 1] // q
            emit += reach
        # V019 rounds the total once, not the marginal cost per added row.
        us = (base + row * k + divisor // 2) // divisor
        score = emit * 10**9 - rate * us * q
        if best is None or score > best:
            best, keep = score, k
    return keep


def verify_price(fields, s, name):
    curve = fields.get("curve", "unrecorded")
    required = {"world", "renewal_tps_x1000", "p_cold_q16", "calibrated_q16"}
    if curve in ("unrecorded", "dead_rows", "disabled", "invalid_confidence"):
        if required.intersection(fields) or (curve in ("disabled", "invalid_confidence") and s["kept"] != s["raw"]):
            raise ValueError(f"inconsistent unpriced step in {name}")
        return {"curve": curve}
    if not required.issubset(fields):
        raise ValueError(f"incomplete pricing inputs in {name}")
    price = {k: int(fields[k]) for k in required - {"calibrated_q16"}}
    price.update(curve=curve, calibrated_q16=vector(fields["calibrated_q16"], s["raw"]))
    keep = priced_k(**price)
    if keep != s["kept"]:
        raise ValueError(f"pricing mismatch in {name} at {s['start']}: replay K={keep}, recorded K={s['kept']}")
    return price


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
        by_case[name].append(s | vectors | verify_price(fields, s, name))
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
    valid = [s[key][i] for s in steps if key in s and s[key][i] >= 0]
    return f"{mean(valid)/65536:.3f}" if valid else "n/a"


def token_costs(lines, cases):
    """Observed case ms per timed token, including non-neural steps."""
    costs = {}
    for line in lines:
        _, marker, result = line.partition("BENCH_RESULT ")
        if not marker:
            continue
        fields = dict(w.split("=", 1) for w in result.partition(" tokens=")[0].split() if "=" in w)
        name = fields["preset"]
        if name not in cases:
            continue
        n, seconds = int(fields["decode_steps"]), float(fields["decode_s"])
        if (name in costs or fields.get("length_policy", "fixed") != "fixed"
                or int(fields["world_size"]) != 2 or int(fields["concurrency"]) != 1
                or n <= 0 or int(fields.get("emitted_tokens", n)) != n
                or not math.isfinite(seconds) or seconds <= 0
                or sum(s["accepted"] + 1 for s in cases[name]) > n):
            raise ValueError(f"invalid or duplicate C1 BENCH_RESULT for {name}")
        costs[name] = 1000 * seconds / n
    if costs.keys() != cases.keys():
        raise ValueError(f"missing BENCH_RESULT for {sorted(cases.keys() - costs.keys())}")
    return costs


def candidates(kept, sure):
    """Choose K using only information available before target verification."""
    yield "full", len(sure)
    for cap in (2, 3, 4, 5):
        yield f"cap{cap}", min(kept, cap)
    reach, emit = 1.0, 1.0
    # Fixed cold prior, no KV adjustment or first-K8 promotion penalty.
    # This is a sensitivity comparison, not a replay of the full C++ planner.
    base = 21 * (1.68 + 5 * 0.0232)
    row = (34.87 - 21) / 7 * (2.45 + 20 * 0.0232)
    best, best_k = 1 / base, 0
    survival = []
    for k, q in enumerate(sure, 1):
        reach *= q / 65536
        survival.append(reach)
        emit += reach
        rate = emit / (base + k * row)
        if rate > best:
            best, best_k = rate, k
    yield "ratio", best_k
    for threshold in (0.12, 0.24, 0.29):
        yield f"reach>{threshold}", sum(p > threshold for p in survival)


def break_even(cases, costs):
    """Score prefixes at recorded starts. The common bonus and draft costs cancel."""
    stats = defaultdict(Counter)
    counts = Counter()
    for name, steps in cases.items():
        for s in steps:
            k = s["kept"]
            if s["checked"] != k:
                counts["mixed"] += 1
                continue
            if -1 in s["sure"]:
                counts["no_sure"] += 1
                continue
            counts["eligible"] += 1
            for label, new_k in candidates(k, s["sure"]):
                lost = s["accepted"] - min(new_k, s["matched"])
                stats[label].update(changed=int(k != new_k), saved=max(k-new_k, 0),
                                    added=max(new_k-k, 0), lost=max(lost, 0), gained=max(-lost, 0),
                                    replacement_ms=lost * costs[name])
    return counts, stats


def report_break_even(cases, costs, row_ms=ROW_MS):
    counts, stats = break_even(cases, costs)
    print(f"Neural prefixes eligible={counts['eligible']} excluded_mixed={counts['mixed']} "
          f"excluded_no_sure={counts['no_sure']}. Caps only shorten kept prefixes.")
    print("Ratio maximizes expected emissions/ms at p=0.0232. Reach uses cumulative raw sure.")
    print("Balance in ms = net rows saved × assumed row ms − lost emissions × observed case ms/token.")
    print("Positive favors the candidate at recorded starts. No future boundaries, cache replay or speedup estimate.")
    for label, s in stats.items():
        rows = s["saved"] - s["added"]
        crossover = f"{s['replacement_ms']/rows:.3f}" if rows else "n/a"
        balances = " ".join(f"balance@{price:g}={rows*price-s['replacement_ms']:+.2f}" for price in row_ms)
        print(f"{label} changed={s['changed']} saved={s['saved']} added={s['added']} "
              f"lost={s['lost']} gained={s['gained']} break_even_ms_per_row={crossover} {balances}")


def report(cases, per_case=False):
    groups = defaultdict(list)
    for name, steps in cases.items():
        label = name[5:].rsplit("_", 1)[0] if name.startswith("sb30_") and not per_case else name
        groups[label].extend(steps)
    groups["all"] = [s for steps in cases.values() for s in steps]
    curves = Counter(s["curve"] for s in groups["all"])
    print(f"Pricing replay checked={curves['legacy'] + curves['tp2_v019']}",
          " ".join(f"{k}={v}" for k, v in sorted(curves.items())))
    for curve in ("legacy", "tp2_v019"):
        priced = [s for s in groups["all"] if s["curve"] == curve]
        if priced:
            print(f"curve={curve} renewal_tps_mean={mean(s['renewal_tps_x1000'] for s in priced)/1000:.2f} "
                  f"decision_p_cold_mean={mean(s['p_cold_q16'] for s in priced)/65536:.4f}")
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
              f"sure={confidence(reached, 'sure', i)} calibrated={confidence(reached, 'calibrated_q16', i)} "
              f"seen={confidence(reached, 'seen', i)} "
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
    parser.add_argument("--break-even", action="store_true", help="compare neural cuts using case BENCH_RESULT timings")
    parser.add_argument("--row-ms", type=float, nargs="+", help=f"override assumed marginal row times {ROW_MS}")
    args = parser.parse_args()
    if args.row_ms and (not args.break_even or any(not math.isfinite(x) or x <= 0 for x in args.row_ms)):
        parser.error("--row-ms requires --break-even and positive finite row times")
    try:
        with args.log.open() as lines:
            cases = parse(lines)
            if args.break_even:
                lines.seek(0)
                costs = token_costs(lines, cases)
        report(cases, args.per_case)
        if args.break_even:
            timed = {name: steps for name, steps in cases.items() if name != "golden_exact"}
            if args.per_case:
                for name, steps in timed.items():
                    print(name)
                    report_break_even({name: steps}, costs, args.row_ms or ROW_MS)
            print("All cases excluding golden_exact")
            report_break_even(timed, costs, args.row_ms or ROW_MS)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
