#!/usr/bin/env python3
"""Summarize TP2 decode logs by case and width. Use --pair rank0.log rank1.log for one run."""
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


def paired_report(left, right, skip=0, include_warmup=False):
    """Compare first rendezvous times on the same replay steps without adding overlapping timers."""
    def groups(lines, rank):
        by_key = defaultdict(list)
        for (case, path, r, kind, depth, width), sample in samples(lines, include_warmup):
            if r != rank:
                raise ValueError(f"expected rank {rank} log, got rank {r}")
            by_key[case, path, kind, depth, width].append(sample)
        return by_key

    a, b = groups(left, 0), groups(right, 1)
    printed = False
    for key in sorted(a.keys() | b.keys()):
        case, path, kind, depth, width = key
        x, y = a[key][skip:], b[key][skip:]
        if not x and not y:
            continue
        if len(x) != len(y):
            print(f"unpaired {key} n0={len(x)} n1={len(y)}")
            continue
        edge, scale = ("draft_first_sum_ms", 1) if kind == "draft" else ("first_wait_us", .001)
        if any(edge not in r for r in x + y):
            continue
        if kind == "verify" and any(l.get("first_wait_layer") != r.get("first_wait_layer")
                                     for l, r in zip(x, y)):
            print(f"unpaired {key} different first wait layers")
            continue
        total = [l["total_ms"] - r["total_ms"] for l, r in zip(x, y)]
        first = [(l[edge] - r[edge]) * scale for l, r in zip(x, y)]
        rest = [t - f for t, f in zip(total, first)]
        print(f"r0-r1 case={case} path={path} kind={kind} rows={width} depth={depth} n={len(x)} "
              f"edge={edge} total_ms={fmean(total):+.3f} first_ms={fmean(first):+.3f} "
              f"rest_ms={fmean(rest):+.3f} median_first_ms={median(first):+.3f}")
        printed = True
    if not printed:
        raise ValueError("no matching groups with first peer timings")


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
    parser.add_argument("--pair", action="store_true", help="compare ranks 0 and 1 from the same run")
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip must be nonnegative")
    if args.pair:
        if len(args.logs) != 2:
            parser.error("--pair requires rank0.log rank1.log")
        try:
            paired_report(*args.logs, args.skip, args.include_warmup)
        except (ValueError, KeyError) as error:
            parser.error(str(error))
        sys.exit(0)
    for log in args.logs:
        print(log.name)
        try:
            report(log, args.skip, args.include_warmup)
        except (ValueError, KeyError) as error:
            parser.error(f"{log.name} {error}")
