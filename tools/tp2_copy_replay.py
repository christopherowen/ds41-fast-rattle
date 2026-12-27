#!/usr/bin/env python3
"""Replay standalone copy proposals and conditional chains at Quick token positions.

Run with Python 3.10+, cargo and rustc. No model, CUDA, or network required.
python3 -B tools/tp2_copy_replay.py kernels/target/astra-quick.ids /tmp/{ca80,a49}_quick30_r0.log

Use --audit-steps with a combined rank 0 DS41_TP2_C1_AUDIT=1 log for
actual step attribution. Requires fixed-length Quick30, hybrid K=8,
baseline SAM and chaining, warmup off, tree off, and source counters.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from tp2_quick_report import IDS_SHA, manifest, read_run, verified
from tp2_c1_report import parse as parse_c1

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kernels/target/tp2-copy-replay"
LOCAL = {"exact", "pld", "skeleton"}


def build():
    """Compile the current controller without bringing in the CUDA mover."""
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--quiet", "--offline", "--locked", "--release",
                    "--manifest-path", str(ROOT / "mover-exec/Cargo.toml"),
                    "--target-dir", str(BUILD)], check=True)
    drafter = (ROOT / "mover/src/drafter.rs").read_text()
    orders = (ROOT / "mover/src/orders.rs").read_text()
    start = drafter.rindex("#[derive(", 0, drafter.index("pub struct C1Policy {"))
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


def replay(exe, ids, records, *, standalone_only=False):
    rows = []
    for line, case in zip(ids.decode().splitlines(), records.values(), strict=True):
        if case["k"] != 8:
            raise ValueError("expected Quick30 K=8")
        rows.append(line.split("|")[1] + "|" + ",".join(map(str, case["tokens"])))
    cmd = [exe, "--standalone-only"] if standalone_only else [exe]
    result = subprocess.run(cmd, input="\n".join(rows), text=True, stdout=subprocess.PIPE, check=True)
    hits = defaultdict(list)
    cases = list(records)
    count = 0
    for row in result.stdout.splitlines():
        if row.startswith("@"):
            if count >= len(cases) or row != f"@{count}":
                raise ValueError("unexpected replay case order")
            case = cases[count]
            count += 1
            continue
        if not count:
            raise ValueError("missing replay case header")
        policy, pos, prefix, source, matched, seq, a = row.split()
        hits[policy].append(Hit(case, int(pos), int(prefix), source, int(matched),
                                tuple(map(int, seq.split(","))), int(a)))
    if count != len(cases):
        raise ValueError("incomplete replay output")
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
        if h.source in LOCAL:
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


# (credit only exact local copies, minimum suffix match to allow K > 5).
# Measure each gate with and without the feedback change.
POLICIES = ((False, 8), (False, 16), (True, 0), (True, 8), (True, 16))
ROW_MS = (5.44, 9.55, 10.1)  # Same sensitivity range as tp2_c1_report.
METRICS = ("changed", "delta_rows", "delta_accepted", *(f"balance@{v:g}" for v in ROW_MS))


def local_pairs(small, large):
    """The two replayed local caps must offer prefixes of the same prediction."""
    def index(events):
        d = {}
        for h in events:
            if h.source in LOCAL:
                key = h.case, h.pos
                if h.depth or key in d:
                    raise ValueError("duplicate or chained local proposal")
                d[key] = h
        return d

    low, high = index(small), index(large)
    if low.keys() != high.keys():
        raise ValueError("local eligibility changed with cap")
    pairs = defaultdict(list)
    for key in sorted(low):
        a, b = low[key], high[key]
        if (a.source != b.source or a.match != b.match or not 0 < b.count <= 8
                or not 0 <= b.accepted <= b.count or a.tokens != b.tokens[:5]
                or a.accepted != min(a.count, b.accepted)):
            raise ValueError(f"inconsistent cap replays at {key}")
        pairs[a.case].append((a, b))
    return pairs


def feedback_bounds(pairs, counts, ms_per_token):
    """Bound one-step changes conditional on earlier *observed* copy outcomes.

    Search ordered nonoverlapping local starts consistent with the four measured
    counters. At position 1 the actual cap is 5. Immediately after a local copy
    its actual outcome fixes the cap and the next eligible copy is mandatory.
    Across gaps we relax all neural/corpus transitions and admit either cap.
    Exact local SAM and PLD are proxies for an exact copy. Preserve their last
    full-hit bit across neural, corpus and structural steps. Only vary the cap,
    never send earlier counterfactual tokens to later proposals.

    Each metric has its own feasible history. The balance for each price uses
    paired changes in rows and accepted tokens on the same baseline path.
    """
    positions = [a.pos for a, _ in pairs]
    zeros = (0,) * (len(METRICS) * len(POLICIES))

    @lru_cache(None)
    def search(i, needed, rows, hits, zero, full, forced):
        if (not 0 <= zero <= needed <= len(pairs) - i or not needed <= rows <= 8 * needed
                or not needed - zero <= hits <= min(rows - zero, 8 * (needed - zero))):
            return None
        if not needed:
            return (zeros, zeros) if forced is None else None
        # A skipped start is inside an unknown earlier step.
        best = search(i + 1, needed, rows, hits, zero, full, None) if forced is None else None
        low, high = pair = pairs[i]
        choices = [pair[forced]] if forced is not None else set(pair)
        for h in choices:
            next_pos = h.pos + 1 + h.accepted
            j = bisect_left(positions, next_pos, i + 1)
            actual_full = h.accepted == h.count
            adjacent = int(actual_full) if j < len(pairs) and positions[j] == next_pos else None
            later = search(j, needed - 1, rows - h.count, hits - h.accepted, zero - int(h.accepted == 0),
                           full if h.source == "skeleton" else actual_full, adjacent)
            if later is None:
                continue
            diff = []
            for exact_only, threshold in POLICIES:
                wide = full if exact_only else h == high
                alt = high if wide and h.match >= threshold else low
                dr, da = alt.count - h.count, alt.accepted - h.accepted
                diff.extend((int(alt != h), dr, da))
                diff.extend(da * ms_per_token - dr * price for price in ROW_MS)
            lo, hi = (tuple(a + b for a, b in zip(edge, diff)) for edge in later)
            if best is None:
                best = lo, hi
            else:
                best = tuple(map(min, best[0], lo)), tuple(map(max, best[1], hi))
        return best

    result = search(0, counts["steps"], counts["draft_rows"], counts["accepted"], counts["zero"],
                    False, 0 if positions and positions[0] == 1 else None)
    search.cache_clear()
    if result is None:
        raise ValueError("no ordered local history fits baseline copy counters")
    lo, hi = result
    width = len(METRICS)
    result = {}
    for i, policy in enumerate(POLICIES):
        j = i * width
        result[policy] = dict(zip(METRICS, zip(lo[j:j+width], hi[j:j+width])))
    return result


def feedback_report(records, hits):
    pairs = local_pairs(hits["base5"], hits["base8"])
    print("Cap 8 vs 5 at overlapping local starts, including the final budget clip")
    for lo, hi in ((0, 6), (6, 8), (8, 16), (16, float("inf"))):
        changed = [(a, b) for options in pairs.values() for a, b in options if lo <= a.match < hi and a != b]
        rows = sum(b.count - a.count for a, b in changed)
        accepted = sum(b.accepted - a.accepted for a, b in changed)
        band = f"{lo}..{hi-1}" if lo < 16 else "16+"
        print(f"  match={band} starts={len(changed)} extra_rows={rows} extra_accepted={accepted} "
              f"cases_with_gain={len({a.case for a, b in changed if b.accepted > a.accepted})}")
    if not any("sources" in r for r in records.values()):
        return
    bounds = []
    for name, row in records.items():
        counts = row["sources"].get("local", dict(steps=0, draft_rows=0, accepted=0, zero=0))
        try:
            bounds.append(feedback_bounds(pairs[name], counts, 1000 / row["per_stream_tok_s"]))
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    print("Feedback=exact arms cap 8 after a full local PLD or exact SAM hit. Neural, corpus and structural steps preserve the bit.")
    print("One-step changes vs baseline, conditional on observed prior copies. Unknown gaps allow either baseline cap.")
    print("Balance in ms = extra accepted × case ms/token − extra rows × assumed ms/row. Positive favors the change.")
    print("Bounds are independent. No estimate of new step boundaries or speed.")
    for policy in POLICIES:
        fields = []
        for label in METRICS:
            lo, hi = (sum(case[policy][label][end] for case in bounds) for end in (0, 1))
            fields.append(f"{label}={lo:.0f}..{hi:.0f}")
        exact, threshold = policy
        print(f"  feedback={'exact' if exact else 'baseline'} min_match_to_widen={threshold}", *fields)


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
        feedback_report(records, hits)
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


def audit_inputs(lines, records):
    """Require one combined baseline run. read_run already checked the manifest ID and golden."""
    controls = [dict(w.split("=", 1) for w in line.split() if "=" in w)
                for line in lines if "TP2_STEP_CONFIG " in line]
    if len(controls) != 1:
        raise ValueError("audit needs one TP2_STEP_CONFIG from rank 0")
    opts = controls[0]
    expected = dict(rank="0", strict_copy="false", exact_sam="false", priced_tail="false",
                    tree="false", chain="true", speedbench_eos="false", replay="None",
                    stream_prices="true", dead_rows="true")
    for key, value in expected.items():
        if opts.get(key) != value:
            raise ValueError(f"audit needs {key}={value}")
    if opts.get("c1_joint", "false") != "false" or opts.get("prices_v019") not in ("true", "false"):
        raise ValueError("audit needs a known linear controller")
    curve = "tp2_v019" if opts["prices_v019"] == "true" else "legacy"
    benches = {}
    for line in lines:
        if "BENCH_RESULT " in line and "preset=sb30_" in line:
            fields = dict(w.split("=", 1) for w in line.split() if "=" in w)
            if fields.get("fixed_k") != "false" or fields.get("dead_rows") != "true":
                raise ValueError("audit needs dynamic K and dead-row pruning")
            benches[fields["preset"]] = fields
    audits = parse_c1(lines)
    if set(benches) != set(records) or set(audits) - set(records) - {"golden_exact"}:
        raise ValueError("unmatched C1 audit or Quick case")
    corpus_active = False
    for name, record in records.items():
        if not record["input_id"] or opts.get("input_fnv64") != record["input_id"]:
            raise ValueError("audit needs the matching Quick input_fnv64")
        if not record.get("sources") or (name in audits) != ("neural" in record["sources"]):
            raise ValueError(f"missing proposal counters or unmatched audit in {name}")
        bench = benches[name]
        skips, chained = map(int, bench["corpus"].split("/"))
        counts = record.get("chains", Counter())
        if (skips != record["sources"].get("corpus", {}).get("steps", 0)
                or not 0 <= chained <= counts["extra"]
                or int(bench["sam_chained"]) + chained != counts["extra"]
                or int(bench["dead_pruned"]) != counts["raw"] - counts["kept"]):
            raise ValueError(f"benchmark counters differ from audit in {name}")
        corpus_active |= bool(skips or chained)
        for step in audits.get(name, ()):
            if step["curve"] != curve or step["world"] != 2:
                raise ValueError(f"inconsistent audit price policy in {name}")
    # Older TP2_STEP_CONFIG records omit --no-corpus-sam. Without a single
    # observed corpus action we cannot tell if that fallback was enabled.
    if not corpus_active:
        raise ValueError("cannot verify corpus fallback was enabled")
    return audits


def audit_steps(records, audits, hits):
    """Recover original step starts. Only the baseline advances the cursor and PLD state."""
    index = {}
    for policy in ("base5", "base8", "exact5", "exact8"):
        for h in hits.get(policy, ()):
            key = policy, h.case, h.pos
            if h.depth or key in index:
                raise ValueError("duplicate or chained standalone proposal")
            index[key] = h

    totals = defaultdict(Counter)
    for name, record in records.items():
        steps = {s["start"]: s for s in audits.get(name, ())}
        observed = defaultdict(Counter)
        refills = Counter()
        failed = set()
        pos, full = 1, False
        end = len(record["tokens"])
        while pos < end:
            cap = "8" if full else "5"
            h = index.get(("base" + cap, name, pos))
            alt = index.get(("exact" + cap, name, pos))
            step = steps.pop(pos, None)
            if h is not None and h.source == "skeleton":
                if alt and alt.source not in {"pld", "corpus", "memory"}:
                    raise ValueError("invalid exact-only fallback")
                dest = alt.source if alt else "dspark"
                totals["reroute"][dest] += 1
                if alt:
                    totals["replacement"].update(rows=alt.count, accepted=alt.accepted)
            elif alt != h:
                raise ValueError("exact-only changed a non-structural start")

            if h is not None:
                if step or h.source not in LOCAL | {"corpus", "memory"}:
                    raise ValueError(f"copy conflicts with recorded policy at {name}/{pos}")
                k, a = h.count, h.accepted
                source = "local" if h.source in LOCAL else "corpus"
                totals[h.source].update(steps=1, rows=k, accepted=a, zero=int(a == 0))
                if source == "local":
                    if h.tokens in failed:
                        totals["repeat"].update(steps=1, accepted=a)
                    if not a:
                        failed.add(h.tokens)
            elif step is not None:
                source = "neural"
                k, a = step["checked"], step["accepted"]
                kept, raw = step["kept"], step["raw"]
                if raw + pos >= end or (not kept and k):
                    raise ValueError(f"invalid neural budget at {name}/{pos}")
                if k > kept:
                    extra, hits_added = k - kept, max(0, a - kept)
                    label = "cut" if kept < raw else "full"
                    totals[label].update(steps=1, rows=extra, accepted=hits_added)
                    if kept < raw:
                        refills.update(refill=extra, refill_hits=hits_added)
            elif pos == end - 1:
                source, k, a = "direct", 0, 0
            else:
                raise ValueError(f"unexplained gap at {name}/{pos}")

            if not 0 <= a <= k < end - pos:
                raise ValueError(f"invalid verification budget at {name}/{pos}")
            observed[source].update(steps=1, draft_rows=k, accepted=a, zero=int(a == 0), emitted=a + 1)
            # verify_linear_with_neural_prefix updates PLD even for neural and
            # corpus steps. The no-drafts arm only observes paging telemetry.
            if k:
                full = a == k
            pos += a + 1

        if steps or set(observed) != set(record["sources"]):
            raise ValueError(f"unmatched steps or sources in {name}")
        for source, counters in observed.items():
            if any(record["sources"][source][key] != v for key, v in counters.items()):
                raise ValueError(f"replayed {source} counters differ in {name}")
            totals["all"].update(counters)
        if "neural" in observed and any(record["chains"][k] != refills[k] for k in ("refill", "refill_hits")):
            raise ValueError(f"refill counters differ in {name}")
    return totals


def report_audit(totals):
    print(f"Matched {totals['all']['steps']} observed Quick steps against all per-source counters.")
    print("Standalone copies at recorded starts. Zero counts proposals rejected at their first token.")
    for source in ("exact", "skeleton", "pld", "corpus", "memory"):
        c = totals[source]
        print(f"  {source} steps={c['steps']} rows={c['rows']} accepted={c['accepted']} zero={c['zero']}")
    print("Local proposals identical to an earlier failed sequence within the same request",
          f"steps={totals['repeat']['steps']} accepted={totals['repeat']['accepted']}")
    print(f"Exact-only reroutes structural starts to {dict(totals['reroute'])}. "
          f"Fallback copies rows={totals['replacement']['rows']} accepted={totals['replacement']['accepted']}.")
    for label, text in (("cut", "Priced tail removes"), ("full", "Priced tail preserves")):
        c = totals[label]
        print(f"{text} chained suffixes on {c['steps']} steps, rows={c['rows']} extra_hits={c['accepted']}")
    print("Fixed recorded starts only. Replacement neural drafts, changed boundaries and throughput are unknown.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-steps", action="store_true",
                        help="attribute observed standalone copies and priced tails from combined C1 audit logs")
    parser.add_argument("ids", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    ids = verified(args.ids, IDS_SHA)
    exe = None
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
        audits = audit_inputs(lines, records) if args.audit_steps else None
        if exe is None:
            exe = build()
        hits = replay(exe, ids, records, standalone_only=args.audit_steps)
        if args.audit_steps:
            report_audit(audit_steps(records, audits, hits))
        else:
            report(records, hits, baseline_policy)


if __name__ == "__main__":
    main()
