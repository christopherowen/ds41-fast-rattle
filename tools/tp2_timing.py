#!/usr/bin/env python3
"""Summarize DS41_TP2_DECODE_TIMING=1 logs, separating ranks, draft and verify widths."""
import argparse
from collections import defaultdict
from math import isfinite
from statistics import fmean, median
import sys


def samples(lines, include_warmup=False):
    cases = {}
    for line in lines:
        _, boundary, text = line.partition("TP2_DECODE_CASE ")
        if boundary:
            fields = dict(part.split("=", 1) for part in text.split() if "=" in part)
            cases[int(fields["rank"])] = (fields["name"], fields["phase"])
            continue
        _, marker, text = line.partition("TP2_DECODE_TIMING ")
        if not marker:
            continue
        if text.startswith("failed"):
            raise ValueError(text.strip())
        fields = dict(part.split("=", 1) for part in text.split() if "=" in part)
        if int(fields.pop("captures")):
            continue
        path = {"1": "eager", "0": "segments", None: "legacy"}[fields.pop("eager", None)]
        if int(fields.pop("stamped", 0)):
            path = "stamps"
        depth = int(fields.pop("depth", 0))
        rank = int(fields.pop("rank"))
        name, phase = cases.get(rank, ("unlabeled", "unknown"))
        if phase == "warmup":
            if not include_warmup:
                continue
            name = "warmup/" + name
        key = (name, path, rank, fields.pop("kind"), depth, int(fields.pop("rows")))
        values = {name: float(value) for name, value in fields.items()}
        if any(not isfinite(x) or x < 0 for x in values.values()):
            raise ValueError("invalid sample " + text.strip())
        # Each phase is printed to three decimals. Proxy service overlaps these
        # intervals and is intentionally excluded from their elapsed time sum.
        phases = [v for k, v in values.items() if k.endswith("_ms") and k != "total_ms"]
        if abs(sum(phases) - values["total_ms"]) > (len(phases) + 1) * 0.000501:
            raise ValueError("incomplete phase partition " + text.strip())
        if "attn_wob_ms" in values:
            values["attn_ms"] = sum(values["attn_" + phase + "_ms"]
                                    for phase in ("qkv", "wqb", "window", "woa", "wob"))
        if "cold_wait_ms" in values:
            values["outside_cold_wait_ms"] = values["total_ms"] - values["cold_wait_ms"]
        yield key, values


def report(lines, skip, include_warmup=False):
    groups = defaultdict(list)
    for key, sample in samples(lines, include_warmup):
        groups[key].append(sample)
    means = {}
    for key, rows in sorted(groups.items()):
        case, path, rank, kind, depth, width = key
        rows = rows[skip:]
        if not rows:
            continue
        names = sorted(set().union(*(r.keys() for r in rows)))
        avg = {name: fmean(r[name] for r in rows if name in r) for name in names}
        means[key] = avg
        if avg.get("hot", 0) and avg.get("moe_hot_ms", 0):
            avg["us_per_hot"] = 1000 * avg["moe_hot_ms"] / avg["hot"]
            # Packed plane bytes per rank divided by measured time, excluding scales.
            avg["hot_payload_GB_s"] = 8.4375 * 2**20 / (1000 * avg["us_per_hot"])
        mid = median(r["total_ms"] for r in rows)
        fields = " ".join(f"{k}={v:.3f}" for k, v in avg.items())
        print(f"rank={rank} kind={kind} rows={width} case={case} path={path} depth={depth} n={len(rows)} median_total_ms={mid:.3f} means {fields}")
        base = means.get((case, path, rank, "verify", 0, 1))
        if kind == "verify" and width > 1 and base:
            common = sorted(avg.keys() & base.keys(), key=lambda k: abs(avg[k] - base[k]), reverse=True)
            delta = " ".join(f"{k}={avg[k] - base[k]:+.3f}" for k in common)
            print(f"rank={rank} verify_rows={width}-1 case={case} path={path} delta {delta}")
    if not means:
        raise ValueError("no uncaptured samples after filtering")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=argparse.FileType("r"), default=[sys.stdin])
    parser.add_argument("--skip", type=int, default=0, help="discard this many warm samples per group")
    parser.add_argument("--include-warmup", action="store_true", help="show labeled warmup groups separately")
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip must be nonnegative")
    for log in args.logs:
        print(log.name)
        try:
            report(log, args.skip, args.include_warmup)
        except (ValueError, KeyError) as error:
            parser.error(f"{log.name} {error}")
