#!/usr/bin/env python3
"""Replay standalone copy proposals and conditional chains at Quick token positions.

Run with Python 3.10+, cargo and rustc. No model, CUDA, or network required.
python3 -B tools/tp2_copy_replay.py kernels/target/astra-quick.ids /tmp/{ca80,a49}_quick30_r0.log
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from tp2_quick_report import IDS_SHA, manifest, read_run, verified

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kernels/target/tp2-copy-replay"


def build():
    """Compile the current controller without bringing in the CUDA mover."""
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--quiet", "--offline", "--locked", "--release",
                    "--manifest-path", str(ROOT / "mover-exec/Cargo.toml"),
                    "--target-dir", str(BUILD)], check=True)
    drafter = (ROOT / "mover/src/drafter.rs").read_text()
    orders = (ROOT / "mover/src/orders.rs").read_text()
    start = drafter.index("fn dspark_stream_prices_enabled()")
    # The controller's only mover dependencies are the order types, BRANCH
    # and Result. No stubs for draft/copy decisions or acceptance scoring.
    controller = drafter[start:drafter.index("#[cfg(test)]", start)]
    orders = orders[orders.rindex("#[derive(", 0, orders.index("pub struct Drafts {")):
                    orders.index("impl Sample {")]
    branch, = (s for s in (ROOT / "mover/src/branches.rs").read_text().splitlines()
               if s.startswith("pub const BRANCH:"))
    (BUILD / "controller.rs").write_text("""
use mover_exec::tree::StreamPriceCurve;
mod error {
    #[derive(Debug)] pub struct Error(pub String);
    pub type Result<T> = std::result::Result<T, Error>;
}
use error::Result;
""" + "mod branches {" + branch + "}\n" + orders + controller)
    src = BUILD / "replay.rs"
    src.write_bytes(Path(__file__).with_suffix(".rs").read_bytes())
    exe = BUILD / "replay"
    subprocess.run(["rustc", "--edition=2024", "-O", "-A", "dead_code", "--extern",
                    f"mover_exec={BUILD}/release/libmover_exec.rlib", "-L",
                    f"dependency={BUILD}/release/deps", str(src), "-o", str(exe)], check=True)
    return exe


@dataclass(frozen=True)
class Hit:
    case: str
    pos: int
    depth: int
    source: str
    match: int
    tokens: tuple[int, ...]
    accepted: int

    @property
    def count(self):
        return len(self.tokens)


def replay(exe, ids, records):
    rows = []
    for line, case in zip(ids.decode().splitlines(), records.values(), strict=True):
        if case["k"] != 8:
            raise ValueError("expected Quick30 K=8")
        rows.append(line.split("|")[1] + "|" + ",".join(map(str, case["tokens"])))
    result = subprocess.run([exe], input="\n".join(rows), text=True, stdout=subprocess.PIPE, check=True)
    hits = defaultdict(list)
    cases = list(records)
    for row in result.stdout.splitlines():
        if row.startswith("@"):
            case = cases[int(row[1:])]
            continue
        policy, pos, prefix, source, matched, seq, a = row.split()
        hits[policy].append(Hit(case, int(pos), int(prefix), source, int(matched),
                                tuple(map(int, seq.split(","))), int(a)))
    return hits


def summary(label, events, chain=False):
    if not events:
        return
    n = len(events)
    accepted = sum(h.accepted for h in events)
    zero = sum(h.accepted == 0 for h in events)
    rows = sum(h.count for h in events)
    gained = accepted if chain else accepted + n
    print(f"{label:23s} n={n:4} proposed={rows:4} accepted={accepted:4} "
          f"yield={gained:4} avg={gained/n:4.2f} zero={zero:4} ({zero/n:5.1%}) "
          f"accepted>=2={sum(h.accepted >= 2 for h in events):4}")


def grouped(events, group, chain=False):
    bins = defaultdict(list)
    for h in events:
        bins[group(h)].append(h)
    for label, values in sorted(bins.items()):
        summary(label, values, chain)


def skeleton_bounds(hits, actual):
    """Bound structural zeroes consistent with the per-prompt local counters.

    Each possible start gets at most one local proposal, with either prior cap.
    The first token (hence zero/nonzero) is identical across these caps. Split
    into two subset sums and join on row count. Ignoring step order, overlap,
    and transitions between caps relaxes feasibility, so bounds are conservative.
    """
    choices = defaultdict(set)
    for h in hits:
        if h.source in {"skeleton", "exact", "pld"}:
            choices[h.pos].add((h.count, h.accepted, h.source == "skeleton"))
    if any(len({a == 0 for _, a, _ in options}) > 1 for options in choices.values()):
        raise ValueError("zero status changed with cap")

    def bounds(want_zero, steps, accepted):
        states = {(0, 0, 0): (0, 0)}
        for options in choices.values():
            if (next(iter(options))[1] == 0) != want_zero:
                continue
            prior = list(states.items())
            for k, a, structural in options:
                for (n, rows, hits), (lo, hi) in prior:
                    if n >= steps or rows + k > actual["draft_rows"] or hits + a > accepted:
                        continue
                    key = n + 1, rows + k, hits + a
                    old_lo, old_hi = states.get(key, (steps, 0))
                    states[key] = min(old_lo, lo + structural), max(old_hi, hi + structural)
        return {r: span for (n, r, a), span in states.items() if (n, a) == (steps, accepted)}

    failed = bounds(True, actual["zero"], 0)
    passed = bounds(False, actual["steps"] - actual["zero"], actual["accepted"])
    valid = [span for r, span in failed.items() if actual["draft_rows"] - r in passed]
    if not valid:
        raise ValueError("observed counters inconsistent with replayed local choices")
    return min(lo for lo, _ in valid), max(hi for _, hi in valid)


def observed(records, hits):
    if not any("sources" in row for row in records.values()):
        print("No source counters. Cannot attribute actual local misses.")
        return
    totals = defaultdict(Counter)
    for case, row in records.items():
        counts = row["sources"].get("local")
        if counts:
            opts = [h for cap in ("base5", "base8") for h in hits[cap] if h.case == case]
            lo, hi = skeleton_bounds(opts, counts)
            for cat in ("all", row["category"]):
                totals[cat].update(counts)
                totals[cat].update(lo=lo, hi=hi)
    print("Observed local copies and bounds on structural first-token misses (assuming baseline policy)")
    for cat, c in sorted(totals.items()):
        print(f"{cat:15s} steps={c['steps']:3} accepted={c['accepted']:3} emitted={c['emitted']:3} "
              f"zero={c['zero']:3} ({c['zero']/c['steps']:.1%}) skeleton_zero={c['lo']}..{c['hi']}")


def fallback(base, candidate, chain=False):
    """Verify that only structural proposals are affected by exact-only SAM."""
    def indexed(events):
        d = {(h.case, h.pos, h.depth): h for h in events}
        if len(d) != len(events):
            raise ValueError("duplicate proposal")
        return d
    old, new = indexed(base), indexed(candidate)
    if new.keys() - old.keys():
        raise ValueError("unexpected new copy opportunity under exact SAM")
    replacements = []
    for key, h in old.items():
        if h.source != "skeleton":
            if new.get(key) != h:
                raise ValueError("non-structural proposal changed under exact SAM")
        elif key in new:
            if new[key].source not in {"pld", "corpus", "memory"}:
                raise ValueError("unexpected structural fallback")
            replacements.append(new[key])
    print(f"  structural replacements={len(replacements)} "
          f"removed={len(old)-len(new)} sources={dict(Counter(h.source for h in replacements))}")
    summary("  replacement only", replacements, chain)


def match_group(h):
    if h.match == 0:
        return h.source + (" K=2" if h.count == 2 else " K!=2")
    band = str(h.match) if h.match < 6 else "6-7" if h.match < 8 else "8+"
    return f"{h.source} match={band}"


def report(records, hits, baseline_policy):
    if baseline_policy:
        observed(records, hits)
    else:
        print("Nonbaseline copy policy recorded. Skipping attribution of actual misses.")
    starts = sum(len(r["tokens"]) - 2 for r in records.values())
    print(f"Standalone opportunities at {starts} overlapping positions. Yield = accepted + one correction/bonus.")
    print("Local cap 5 or 8 depending on unknown prior acceptance. Corpus/memory cap 8 throughout.")
    for cap in ("5", "8"):
        for policy in ("base", "strict", "exact"):
            summary(policy + cap, hits[policy + cap])
        fallback(hits["base" + cap], hits["exact" + cap])
    print("Baseline cap 5 by source and matched context length")
    base = hits["base5"]
    grouped(base, lambda h: h.source)
    grouped(base, match_group)
    print("Conditional chain opportunities on baseline non-copy starts only. Yield = additional accepted tokens.")
    print("Each eligible prefix length is assumed correct. Actual pruning, rejections and cold throttling are unknown.")
    chain = hits["chain"]
    summary("chain", chain, True)
    summary("chain_exact", hits["chain_exact"], True)
    fallback(chain, hits["chain_exact"], True)
    grouped(chain, lambda h: h.source, True)
    grouped([h for h in chain if h.source in {"exact", "skeleton"}], match_group, True)
    print("Sensitivity of the baseline exact chains to minimum suffix length")
    for m in (4, 6):
        summary(f"exact minimum {m}", [h for h in chain if h.source == "exact" and h.match >= m], True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    ids = verified(args.ids, IDS_SHA)
    exe = build()
    baseline = None
    for log in args.logs:
        lines = log.read_text().splitlines()
        baseline_policy = True
        for line in lines:
            if "TP2_STEP_CONFIG " in line:
                fields = dict(w.split("=", 1) for w in line.split() if "=" in w)
                baseline_policy &= fields.get("exact_sam") == fields.get("strict_copy") == "false"
            if "BENCH_RESULT " in line and "preset=sb30_" in line:
                fields = dict(w.split("=", 1) for w in line.split() if "=" in w)
                if any(fields[k] != v for k, v in {"spec_mode": "hybrid", "warmup_rounds": "0",
                                                    "spec_k": "8", "c1_tree": "0/0/0"}.items()):
                    raise ValueError("need hybrid, --spec-k 8, no warmup, no tree")
        records = read_run(lines, manifest(ids))
        if any(row["policy"] != "fixed" for row in records.values()):
            raise ValueError("copy replay needs fixed lengths because its position comparisons assume complete answers")
        print(log)
        if baseline is not None:
            diffs = [(case, j) for case, row in records.items()
                     for j, tok in enumerate(row["tokens"]) if tok != baseline[case]["tokens"][j]]
            print(f"Token changes versus first log={len(diffs)} first={diffs[:1]}. Runs scored independently.")
        else:
            baseline = records
        report(records, replay(exe, ids, records), baseline_policy)


if __name__ == "__main__":
    main()
