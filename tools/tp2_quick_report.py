#!/usr/bin/env python3
"""Check fixed-length or EOS-limited tp2_bench Quick logs, compare every token and price the expert traffic."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
import math
from itertools import zip_longest
from pathlib import Path
from statistics import geometric_mean

from tp2_speedbench import IDS_SHA, input_fnv64, labeled_prompts, verified

EOS = 1
QUICK_CAP = 159  # excludes the token produced by prefill
SESSION_FNV = "32483392bbe67a0c"


def manifest(ids):
    return {f"sb30_{cat}_{i:02}": (cat, tokens) for i, (cat, tokens) in enumerate(labeled_prompts(ids))}


def read_run(lines, cases):
    return read_bench(lines, cases, "file", input_fnv64(cases.values()), QUICK_CAP)


def check_session(events, end, cases, records):
    """Verify the unscored traffic from the actual token lines as well as the device summary."""
    expected_end = dict(transport="engine", prefix_cache="false", checks="PASS",
                        primes="32", measured="30", sentinels="2")
    if len(end) != 1 or any(end[0].get(k) != v for k, v in expected_end.items()):
        raise ValueError("incomplete or failed Quick session")
    names = list(cases)
    shape = [("usage_probe", 42, 8), ("tools_probe", len(cases[names[0]][1]), 16),
             ("warm0", 42, 64), ("warm1", 43, 64), ("warm2", 3403, 64), ("long", 8266, 1)]
    for k, name in enumerate(names + names[:2]):
        size = len(cases[name][1])
        shape.extend([(f"prime_{k:02}", size, 1), (name if k < 30 else f"sentinel_{k-30:02}", size, 160)])
    if [e[0] for e in events] != [s[0] for s in shape]:
        raise ValueError("wrong Quick session order")
    for (name, fields, ids), (_, size, limit) in zip(events, shape):
        if fields is None:
            continue
        if (not isinstance(ids, list) or not 1 <= len(ids) <= limit
                or any(type(t) is not int or not 0 <= t < 129280 for t in ids)
                or EOS in ids[:-1] or (len(ids) < limit and ids[-1] != EOS)
                or (int(fields["prompt"]), int(fields["limit"]), int(fields["count"])) != (size, limit, len(ids))):
            raise ValueError(f"invalid Quick session item {name}")
        if name.startswith(("prime_", "sentinel_")):
            target = names[int(name.split("_")[1]) % len(names)]
            if ids != records[target]["tokens"][:limit]:
                raise ValueError(f"Quick session token mismatch at {name}")


def read_bench(lines, cases, source_kind, expected_id, decode_limit):
    """Validate a fixed input set. Only read_run defines a scored Quick workload."""
    records = {}
    sources = defaultdict(dict)
    chains = {}
    summaries = []
    exact = False
    configured = set()
    sessions, events, session_end = set(), [], []
    input_id = None
    for line in lines:
        if "TP2_STEP_CONFIG " in line:
            opts = dict(w.split("=", 1) for w in line.split() if "=" in w)
            if "input_fnv64" in opts:
                input_id = opts["input_fnv64"]
                if input_id != expected_id:
                    raise ValueError(f"Quick input ID mismatch: {input_id}, expected {expected_id}")
            if "speedbench_eos" in opts:
                configured.add({"true": "eos", "false": "fixed"}[opts["speedbench_eos"]])
            active = {"true": True, "false": False}[opts.get("speedbench_session", "false")]
            sessions.add(active)
            if active and (opts.get("warmup_fnv64") != SESSION_FNV or "input_fnv64" not in opts):
                raise ValueError("unexpected Quick session inputs")
        if "TP2_QUICK_SESSION " in line:
            session_end.append(dict(w.split("=", 1) for w in line.split() if "=" in w))
        if "TP2_QUICK_AUX " in line:
            header, _, values = line.partition(" tokens=")
            fields = dict(w.split("=", 1) for w in header.split() if "=" in w)
            events.append((fields["name"], fields, json.loads(values)))
            continue
        if "SPEC_EXACT_VS_K0 PASS (65/65 " in line:
            exact = True
        if "SPEEDBENCH_30_SUMMARY " in line:
            summaries.append(dict(w.split("=", 1) for w in line.split() if "=" in w))
        _, counters, payload = line.partition("TP2_CHAINS ")
        if counters:
            fields = dict(w.split("=", 1) for w in payload.split() if "=" in w)
            name = fields["name"]
            if name in cases:
                if name in chains:
                    raise ValueError(f"duplicate chain counters for {name}")
                chains[name] = {k: int(fields[k]) for k in (
                    "steps", "raw", "kept", "hits", "cuts", "extra", "extra_hits", "refill",
                    "refill_hits", "same_first")}
            continue
        _, counters, payload = line.partition("TP2_PROPOSALS ")
        if counters:
            fields = dict(w.split("=", 1) for w in payload.split() if "=" in w)
            name = fields["name"]
            if name in cases:
                source = fields["source"]
                if source in sources[name]:
                    raise ValueError(f"duplicate {source} counters for {name}")
                counts = {k: int(fields[k]) for k in ("steps", "accepted", "emitted", "zero", "draft_rows")}
                ms = float(fields["ms_per_token"])
                if (not math.isfinite(ms) or ms < 0 or min(counts.values()) < 0
                        or not 0 < counts["steps"] <= counts["emitted"]
                        or not counts["steps"] - counts["zero"] <= counts["accepted"] <= counts["draft_rows"]
                        or counts["zero"] > counts["steps"] or counts["accepted"] > counts["emitted"]):
                    raise ValueError(f"invalid {source} counters for {name}")
                sources[name][source] = dict(ms=ms * counts["emitted"], **counts)
            continue
        _, marker, text = line.partition("BENCH_RESULT ")
        if not marker:
            continue
        fields, _, output = text.partition(" tokens=")
        data = dict(w.split("=", 1) for w in fields.split() if "=" in w)
        name = data["preset"]
        if name == "golden_exact":
            if data.get("length_policy", "fixed") != "fixed":
                raise ValueError("the separate golden check must stay fixed")
            continue
        if name not in cases or name in records:
            raise ValueError(f"unexpected or duplicate case {name}")
        events.append((name, None, None))
        cat, prompt = cases[name]
        policy = data.get("length_policy", "fixed")
        if policy not in ("fixed", "eos"):
            raise ValueError(f"unknown length policy for {name}")
        if any(int(data[key]) != expected for key, expected in
               (("world_size", 2), ("concurrency", 1), ("warmup_steps", 0), ("prefill_len", len(prompt)))):
            raise ValueError(f"{name} has mismatched geometry or input length")
        if int(data.get("decode_limit", decode_limit if policy == "fixed" else -1)) != decode_limit:
            raise ValueError(f"invalid decode limit for {name}")
        emitted = int(data["decode_steps"])
        tokens = json.loads(output)
        if (not isinstance(tokens, list) or not 0 <= emitted <= decode_limit or len(tokens) != emitted + 1
                or any(type(t) is not int or not 0 <= t < 129280 for t in tokens)):
            raise ValueError(f"invalid generated tokens for {name}")
        if policy == "fixed":
            if emitted != decode_limit:
                raise ValueError(f"fixed length expected for {name}")
        elif EOS in tokens[:-1] or (emitted < decode_limit and tokens[-1] != EOS):
            raise ValueError(f"invalid EOS boundary for {name}")
        values = {k: float(data[k]) for k in ("per_stream_tok_s", "avg_hot_experts", "avg_cold_experts",
                                               "nvme_ms_mean", "draft_ms_mean")}
        if (any(not math.isfinite(v) or v < 0 for v in values.values())
                or bool(values["per_stream_tok_s"]) != bool(emitted)):
            raise ValueError(f"invalid measurements for {name}")
        steps = int(data["verify_batches"])
        if not 0 <= steps <= emitted or bool(steps) != bool(emitted):
            raise ValueError(f"invalid verify count for {name}")
        k = int(data["spec_k"])
        if not 0 <= k <= 8 or (k == 0 and steps != emitted):
            raise ValueError(f"inconsistent speculative depth or K0 step count for {name}")
        # Legacy accepted_per_step counted emissions. Modern verifiers exclude
        # the terminal winner from accepted drafts, even if it matched EOS.
        if policy == "eos" or any(key in data for key in ("emitted_per_step", "accepted_drafts", "emitted_tokens")):
            if (int(data["emitted_tokens"]) != emitted or int(data["accepted_drafts"]) != emitted - steps
                    or not math.isclose(float(data["accepted_per_step"]), (emitted - steps) / max(steps, 1), abs_tol=0.00501)
                    or not math.isclose(float(data["emitted_per_step"]), emitted / max(steps, 1), abs_tol=0.00501)):
                raise ValueError(f"inconsistent accepted vs emitted counts for {name}")
        records[name] = dict(category=cat, tokens=tokens, steps=steps, k=k, policy=policy, emitted=emitted, **values)
    if list(records) != list(cases) or len(summaries) != 1 or not exact:
        raise ValueError("need one ordered Quick run and the separate 65/65 K0 check")
    if sources:
        for name, record in records.items():
            entries = list(sources[name].values())
            if (sum(s["emitted"] for s in entries) != record["emitted"] or
                    sum(s["accepted"] for s in entries) != record["emitted"] - record["steps"] or
                    sum(s["steps"] for s in entries) != record["steps"]):
                raise ValueError(f"incomplete proposal counters for {name}")
            record["sources"] = sources[name]
    if chains:
        if set(chains) != {name for name in records if "neural" in sources[name]}:
            raise ValueError("chain counters must cover exactly the linear neural cases")
        for name, c in chains.items():
            n = sources[name]["neural"]
            if (min(c.values()) < 0 or c["steps"] != n["steps"]
                    or c["kept"] + c["extra"] != n["draft_rows"]
                    or c["hits"] + c["extra_hits"] != n["accepted"]
                    or not c["hits"] <= c["kept"] <= c["raw"]
                    or not c["same_first"] <= c["cuts"] <= min(c["steps"], c["raw"] - c["kept"])
                    or c["same_first"] > c["refill"]
                    or not c["refill_hits"] <= c["refill"] <= c["extra"]
                    or not 0 <= c["extra_hits"] - c["refill_hits"] <= c["extra"] - c["refill"]
                    or (c["cuts"] == 0 and (c["refill"] or c["raw"] != c["kept"]))):
                raise ValueError(f"inconsistent chain counters for {name}")
            records[name]["chains"] = c
    if len({r["k"] for r in records.values()}) != 1:
        raise ValueError("inconsistent --spec-k across prompts")
    summary = summaries[0]
    policy = summary.get("length_policy", "fixed")
    if {r["policy"] for r in records.values()} != {policy} or configured - {policy}:
        raise ValueError("inconsistent length policy across cases, configuration and summary")
    if policy == "eos" or "emitted_tokens" in summary or "eos_prompts" in summary:
        emitted = sum(r["emitted"] for r in records.values())
        stopped = sum(policy == "eos" and r["tokens"][-1] == EOS for r in records.values())
        if int(summary.get("emitted_tokens", -1)) != emitted or int(summary.get("eos_prompts", -1)) != stopped:
            raise ValueError("inconsistent suite emission or EOS counts")
    if summary.get("golden_spec_exact", summary.get("spec_exact")) != "PASS":
        raise ValueError("separate golden sentinel did not pass")
    for key, want in dict(source=source_kind, prompts="30", warmup_steps="0", decode_steps=str(decode_limit)).items():
        if summary[key] != want:
            raise ValueError(f"unexpected {key} in summary")
    active = sessions == {True}
    if len(sessions) > 1 or (not active and (session_end or len(events) != len(records))):
        raise ValueError("inconsistent Quick session configuration")
    if active:
        if policy != "eos" or source_kind != "file" or len(records) != 30 or decode_limit != QUICK_CAP:
            raise ValueError("unexpected Quick session geometry")
        check_session(events, session_end, cases, records)
    for record in records.values():
        record["session"] = active
        record["input_id"] = input_id
    return records


def compare(base, other):
    if any(base[n].get("session") != other[n].get("session") for n in base.keys() & other.keys()):
        raise ValueError("cannot compare different Quick session schedules")
    if list(base) != list(other) or any(base[n]["policy"] != other[n]["policy"] for n in base):
        raise ValueError("cannot compare different prompt order or length policies")
    failures = []
    different = 0
    for index, name in enumerate(base):
        left, right = base[name]["tokens"], other[name]["tokens"]
        pairs = zip_longest(left, right, fillvalue="end")
        changes = [(i, a, b) for i, (a, b) in enumerate(pairs) if a != b]
        if changes:
            i, a, b = changes[0]
            failures.append(f"{name} first mismatch at zero-based token {i}, {a} vs {b} "
                            f"({len(changes)} different IDs, lengths {len(left)} vs {len(right)}, --speedbench-replay {index})")
            different += len(changes)
    if failures:
        noun = "prompt" if len(failures) == 1 else "prompts"
        raise ValueError(f"{different} different IDs across {len(failures)} {noun}. " + " | ".join(failures))


def report(records):
    first = next(iter(records.values()))
    print(f"spec_k={first['k']} length_policy={first['policy']}")
    by_cat = defaultdict(list)
    for row in records.values():
        by_cat[row["category"]].append(row)
    by_cat["all"] = list(records.values())
    for name, rows in by_cat.items():
        emitted = sum(r["emitted"] for r in rows)
        if not emitted:
            print(f"{name} n={len(rows)} geomean=0.00 no decode tokens")
            continue
        steps = sum(r["steps"] for r in rows)
        def per_token(key):
            return sum(r[key] * r["steps"] for r in rows) / emitted
        hot = per_token("avg_hot_experts")
        cold = per_token("avg_cold_experts")
        tps = geometric_mean(r["per_stream_tok_s"] for r in rows) if all(r["emitted"] for r in rows) else 0.0
        print(f"{name} n={len(rows)} geomean={tps:.2f} emitted/step={emitted/steps:.2f} "
              f"hot/tok={hot:.2f} cold/tok={cold:.2f} packed_MiB/tok={(hot+cold)*8.4375:.1f} "
              f"proxy_ms/tok={per_token('nvme_ms_mean'):.2f} draft_ms/tok={per_token('draft_ms_mean'):.2f}")
        totals = defaultdict(lambda: defaultdict(float))
        chains = Counter()
        for r in rows:
            chains.update(r.get("chains", {}))
            for source, counts in r.get("sources", {}).items():
                for k, value in counts.items():
                    totals[source][k] += value
        for source, t in sorted(totals.items()):
            steps, emitted = t["steps"], t["emitted"]
            print(f"  {source} steps={steps:.0f} zero={t['zero']:.0f} zero_pct={100*t['zero']/steps:.1f} "
                  f"accepted/step={t['accepted']/steps:.2f} emitted/step={emitted/steps:.2f} "
                  f"rows/tok={(steps+t['draft_rows'])/emitted:.2f} ms/tok={t['ms']/emitted:.2f}")
        if chains:
            print(f"  neural hits/kept={chains['hits']}/{chains['kept']} cuts={chains['cuts']} "
                  f"tail hits/rows={chains['extra_hits']}/{chains['extra']} "
                  f"after_cut={chains['refill_hits']}/{chains['refill']} same_first={chains['same_first']}")
    outputs = [r["tokens"] for r in records.values()]
    digest = hashlib.sha256(json.dumps(outputs, separators=(",", ":")).encode()).hexdigest()
    early = sum(EOS in t[:QUICK_CAP] for t in outputs)
    input_id = next(iter(records.values()))["input_id"]
    if next(iter(records.values())).get("session"):
        short = sum(r["emitted"] < 32 for r in records.values())
        print(f"quick_session=engine prefix_cache=false primes=32 sentinels=2 below_32_decode_tokens={short}")
    print(f"input_fnv64={input_id or 'unavailable_labels_and_lengths_only'} output_sha256={digest} "
          f"prompts_with_early_eos={early} generated_ids={sum(map(len, outputs))}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=Path, help="frozen Quick IDs from tp2_speedbench.py")
    parser.add_argument("logs", nargs="+", type=Path, help="rank 0 logs, one run per file")
    args = parser.parse_args()
    baseline = None
    try:
        cases = manifest(verified(args.ids, IDS_SHA))
        for log in args.logs:
            with log.open() as lines:
                run = read_run(lines, cases)
            print(f"{log} per-rank plane estimates, proxy service may overlap")
            report(run)
            if baseline is None:
                baseline = run
            else:
                compare(baseline, run)
                print(f"All {sum(len(r['tokens']) for r in run.values())} emitted IDs agree with the first log.")
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
