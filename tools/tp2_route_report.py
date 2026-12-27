#!/usr/bin/env python3
"""Check a TP2RTE01 decode route trace and compare demand cache policies.

Use a complete rank 0 DS41_TP2_ROUTE_TRACE file. The ordered TP2
COLD_BESIDE recorder covers passes of up to 16 rows. The wire
format allows 1..48. Gaps may represent prefill or unrecorded passes. Each
layer restarts independently from the next observed resident set after a gap,
capacity change, overflow or incompatible admission. No future information
crosses these boundaries. Each expert is counted once per active layer set.

Belady (MIN) is an offline lower bound on demand misses, with mandatory
admission, equal expert sizes and the entire current set pinned. LRU breaks
recency ties by evicting the lower expert ID first. Extra slots start empty.
Recorded NVMe time is a proxy and can overlap other work. No policy here
predicts wall time, changed routing or a throughput gain.

Use --quick IDS RANK0_LOG for a matched, cold-start Quick30 run. This
validates the trace against each case and excludes both golden passes
before scoring. A case must have one visible prefill and continuous
decode coverage across all layers, without overflow or external additions.
"""
import argparse
from collections import Counter, OrderedDict, defaultdict
import math
from pathlib import Path
import re
from struct import Struct
from typing import NamedTuple

MAGIC = b"TP2RTE01"
HEADER = Struct("<QII")
LAYER = Struct("<HHI48s48s48s")
LAYERS = 40
EXPERTS = 384
EXTRAS = (0, 8, 16)
WINDOWS = (1, 2, 4, 8)


class Layer(NamedTuple):
    cap: int
    nvme_us: int
    resident: int
    active: int
    cold: int


class Frame(NamedTuple):
    index: int
    rows: int
    layers: tuple


def parse(stream):
    """Read through the exact footer before returning any data for analysis."""
    if stream.read(len(MAGIC)) != MAGIC:
        raise ValueError("missing TP2RTE01 signature")
    frames = []
    while True:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"missing footer or truncated header after {len(frames)} passes")
        index, rows, flags = HEADER.unpack(header)
        if flags:
            raise ValueError(f"pass {index} has unknown flags {flags:#x}")
        if not index:
            if rows != len(frames):
                raise ValueError(f"footer reports {rows} passes, decoded {len(frames)}")
            if stream.read(1):
                raise ValueError("trailing bytes after footer")
            return frames
        if frames and index <= frames[-1].index:
            raise ValueError(f"non-increasing pass index {index}")
        if not 1 <= rows <= 48:
            raise ValueError(f"pass {index} has invalid row count {rows}")
        body = stream.read(LAYERS * LAYER.size)
        if len(body) != LAYERS * LAYER.size:
            raise ValueError(f"truncated pass {index} at layer {len(body) // LAYER.size}")
        layers = []
        for i, (cap, reserved, us, r, a, c) in enumerate(LAYER.iter_unpack(body)):
            resident = int.from_bytes(r, "little")
            active = int.from_bytes(a, "little")
            cold = int.from_bytes(c, "little")
            if reserved or not 1 <= cap <= EXPERTS or resident.bit_count() > cap:
                raise ValueError(f"pass {index} layer {i} invalid cap, occupancy or reserved bits")
            if not 0 < active.bit_count() <= min(EXPERTS, rows * 6):
                raise ValueError(f"pass {index} layer {i} invalid active count for {rows} rows")
            if cold != active & ~resident:
                raise ValueError(f"pass {index} layer {i} cold set disagrees with resident and active sets")
            layers.append(Layer(cap, us, resident, active, cold))
        frames.append(Frame(index, rows, tuple(layers)))


def boundary(prev, cur, layer):
    """Explain the first reason a transition cannot be modeled continuously."""
    if prev is None:
        return "start"
    if cur.index != prev.index + 1:
        return "gap"
    old, new = prev.layers[layer], cur.layers[layer]
    if old.active.bit_count() > old.cap:
        return "after_overflow"
    if old.cap != new.cap:
        return "capacity"
    admitted = old.resident | old.cold
    if new.resident & ~admitted:
        return "external_add"
    if old.active & ~new.resident:
        return "lost_pin"
    if new.resident.bit_count() != min(old.cap, admitted.bit_count()):
        return "external_drop"
    return None


def experts(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def simulate(initial, cap, masks, extras=EXTRAS):
    """Yield per-pass (MIN misses, LRU misses) tuples for each capacity."""
    sizes = [min(EXPERTS, cap + n) for n in extras]
    caches = [set(experts(initial)) for _ in sizes]
    lrus = [OrderedDict.fromkeys(experts(initial)) for _ in sizes]
    # Future positions are stored backwards so each visit pops once. At eviction
    # time the front of the remaining future for every unpinned ID is exact.
    future = [[] for _ in range(EXPERTS)]
    active = [tuple(experts(mask)) for mask in masks]
    for i in reversed(range(len(active))):
        for e in active[i]:
            future[e].append(i)
    never = len(active)
    next_use = [f[-1] if f else never for f in future]
    for ids in active:
        if len(ids) > cap:
            raise ValueError("active set exceeds capacity in modeled segment")
        for e in ids:
            f = future[e]
            f.pop()
            next_use[e] = f[-1] if f else never
        misses = []
        for size, cache, lru in zip(sizes, caches, lrus):
            before = len(cache)
            # Remove pins temporarily. Only inactive residents can be victims.
            cache.difference_update(ids)
            miss = len(ids) - (before - len(cache))
            while len(cache) + len(ids) > size:
                cache.remove(max(cache, key=next_use.__getitem__))
            cache.update(ids)
            # All active IDs become newer than every potential victim.
            old_len = len(lru)
            for e in ids:
                lru[e] = None
                lru.move_to_end(e)
            misses.append((miss, len(lru) - old_len))
            while len(lru) > size:
                lru.popitem(last=False)
        yield misses


def analyze(frames):
    """Return counters for all layer visits, individual layers and row counts."""
    total = Counter(passes=len(frames), rows=sum(f.rows for f in frames))
    layers = [Counter() for _ in range(LAYERS)]
    by_rows = defaultdict(Counter)
    for frame in frames:
        by_rows[frame.rows]["passes"] += 1
    for layer, stats in enumerate(layers):
        start = 0
        while start < len(frames):
            frame = frames[start]
            first = frame.layers[layer]
            if first.active.bit_count() > first.cap:
                # The transient overflow path has different admission rules.
                event = dict(visits=1, active=first.active.bit_count(), cold=first.cold.bit_count(),
                             nvme_us=first.nvme_us, cold_nvme_us=first.nvme_us, overflow=1,
                             excluded_cold=first.cold.bit_count())
                stats.update(event)
                by_rows[frame.rows].update(event)
                start += 1
                continue
            reason = boundary(frames[start-1] if start else None, frame, layer)
            stats[reason] += 1
            stats["segments"] += 1
            end = start + 1
            while end < len(frames):
                state = frames[end].layers[layer]
                if state.active.bit_count() > state.cap or boundary(frames[end-1], frames[end], layer):
                    break
                end += 1
            masks = [frames[j].layers[layer].active for j in range(start, end)]
            missed = seen = observed = ideal = 0
            for i, models in enumerate(simulate(first.resident, first.cap, masks)):
                f = frames[start+i]
                state = f.layers[layer]
                cold = state.cold
                n = cold.bit_count()
                observed += n
                ideal += models[0][0]
                event = dict(visits=1, active=state.active.bit_count(), cold=n, nvme_us=state.nvme_us,
                             modeled=n, first=(cold & ~missed).bit_count(), repeat=(cold & missed).bit_count(),
                             seen=(cold & seen).bit_count())
                missed |= cold
                seen |= state.active
                for extra, (optimal, lru) in zip(EXTRAS, models):
                    event[f"min{extra}"] = optimal
                    event[f"lru{extra}"] = lru
                if n:
                    event["cold_nvme_us"] = state.nvme_us
                    # Count each missed ID at most once per horizon. A later use
                    # beyond a boundary is unknown, not evidence of no reuse.
                    upcoming = 0
                    for j in range(1, WINDOWS[-1]+1):
                        if i+j < len(masks):
                            upcoming |= masks[i+j]
                        if j in WINDOWS:
                            hits = (cold & upcoming).bit_count()
                            event[f"reuse{j}"] = hits
                            if i+j >= len(masks):
                                event[f"censored{j}"] = n - hits
                stats.update(event)
                by_rows[f.rows].update(event)
            if ideal > observed:
                raise ValueError(f"pass {frame.index} layer {layer} observed fewer misses than feasible")
            start = end
        total.update(stats)
    return total, layers, by_rows


def room(s):
    return s["modeled"] - s["min0"]


def quick_groups(frames, lines, cases):
    """Match one complete rank-0 trace, including the two non-timed sentinel passes."""
    from tp2_quick_report import read_run
    return matched_groups(frames, lines, cases, read_run(lines, cases))


def matched_groups(frames, lines, cases, records):
    """Reconcile logged counters with a validated benchmark and exclude the sentinels."""

    def fields(line):
        return dict(word.split("=", 1) for word in line.split() if "=" in word)

    configs = [fields(line) for line in lines if "TP2_STEP_CONFIG " in line]
    counts = [fields(line) for line in lines if "TP2_ROUTE_TRACE " in line and "frames=" in line]
    if len(configs) != 1 or configs[0].get("rank") != "0" or not configs[0].get("input_fnv64"):
        raise ValueError("need one fingerprinted rank-0 configuration")
    if len(counts) != 1 or counts[0].get("rank") != "0" or int(counts[0]["frames"]) != len(frames):
        raise ValueError("rank-0 route footer does not match trace")
    markers = [(int(hit[1]), int(hit[2])) for line in lines
               if (hit := re.search(r"\[tp2_paging\] pass#(\d+) rows=(\d+) doorbell=0\b", line))]
    golden = [fields(line) for line in lines if "BENCH_RESULT " in line and "preset=golden_exact " in line]
    if (len(markers) != len(records) + 2 or len(golden) != 1 or int(golden[0]["decode_steps"]) != 64
            or not 1 <= int(golden[0]["verify_batches"]) <= 64):
        raise ValueError("expected one prefill per prompt and two golden prefills")

    cursor = scan = 0

    def take(i, name, width, steps, values):
        nonlocal cursor, scan
        if markers[i] != (cursor + 1, width):
            raise ValueError(f"{name}: missing or unexpected prefill at pass {cursor + 1}")
        cursor += 1
        group = frames[scan:scan + steps]
        if len(group) != steps or any(f.index != cursor + j + 1 for j, f in enumerate(group)):
            raise ValueError(f"{name}: verify passes are missing or out of order")
        scan += steps
        cursor += steps
        if values is None:
            if any(f.rows != 1 for f in group):
                raise ValueError("golden K0 pass has more than one row")
        elif steps:
            cold = hot = us = 0
            for frame in group:
                for state in frame.layers:
                    n = state.cold.bit_count()
                    cold += n
                    hot += state.active.bit_count() - n
                    us += state.nvme_us
            for key, total, tol in (("avg_hot_experts", hot, 0.05001), ("avg_cold_experts", cold, 0.05001),
                                    ("nvme_ms_mean", us / 1000, 0.00501)):
                if not math.isclose(total / steps, float(values[key]), abs_tol=tol, rel_tol=0):
                    raise ValueError(f"{name}: trace {key} disagrees with rank-0 log")
        return group

    groups = {}
    for i, (name, data) in enumerate(records.items()):
        groups[name] = take(i, name, len(cases[name][1]), data["steps"], data)
    sentinel = golden[0]
    width = int(sentinel["prefill_len"])
    take(len(records), "golden_spec", width, int(sentinel["verify_batches"]), sentinel)
    take(len(records) + 1, "golden_k0", width, 64, None)
    if scan != len(frames):
        raise ValueError("extra passes after golden K0")
    return groups


def entry_costs(groups):
    """One miss per used ID absent at entry is unavoidable for a demand-only cache.

    The final frame records pre-admission residents. The union with its active
    experts bounds the post-admission set from above, so additions beyond that
    union are a lower bound on new residents between two measured cases.
    """
    previous = None
    for name, group in groups.items():
        stats = Counter(steps=len(group))
        if not group:
            previous = None
            yield name, stats
            continue
        for layer, first in enumerate(group[0].layers):
            seen = 0
            for j, frame in enumerate(group):
                state = frame.layers[layer]
                if state.active.bit_count() > state.cap or (j and boundary(group[j-1], frame, layer)):
                    raise ValueError(f"{name}: discontinuous admission at pass {frame.index} layer {layer}")
                seen |= state.active
                misses = state.cold.bit_count()
                stats["cold"] += misses
                stats["proxy_us"] += state.nvme_us
                if misses:
                    stats["cold_layers"] += 1
                    if misses == 1:
                        stats["single_layers"] += 1
                        stats["single_us"] += state.nvme_us
                if j < 5:
                    stats["first_five"] += misses
            stats["entry_absent"] += (seen & ~first.resident).bit_count()
            if previous is not None:
                last = previous.layers[layer]
                new = first.resident & ~(last.resident | last.active)
                stats["new_min"] += new.bit_count()
                stats["new_used_min"] += (seen & new).bit_count()
        stats["other"] = stats["cold"] - stats["entry_absent"]
        previous = group[-1]
        yield name, stats


def quick_report(groups):
    results = list(entry_costs(groups))
    total = sum((stats for _, stats in results), Counter())
    print("Timed Quick prompts only. new_min and new_used_min bound additions between cases from below.")
    for name, s in results + [("all", total)]:
        print(f"case={name} steps={s['steps']} cold={s['cold']} entry_absent={s['entry_absent']} "
              f"other={s['other']} first_five={s['first_five']} new_min={s['new_min']} "
              f"new_used_min={s['new_used_min']} single_layers={s['single_layers']}/{s['cold_layers']} "
              f"single_ms={s['single_us']/1000:.3f} proxy_ms={s['proxy_us']/1000:.3f}")


def report(frames):
    total, layers, by_rows = analyze(frames)
    print(f"passes={total['passes']} rows={total['rows']} layer_visits={total['visits']} "
          f"segments={total['segments']} overflow_excluded={total['overflow']} excluded_cold={total['excluded_cold']}")
    print("Segment starts by layer", *(f"{key}={total[key]}" for key in
          ("start", "gap", "capacity", "after_overflow", "external_add", "external_drop", "lost_pin")))
    print("Observed totals include overflow. NVMe ms is a recorded proxy, not a savings estimate.")
    print(f"cold={total['cold']} cold_nvme_ms={total['cold_nvme_us']/1000:.3f} "
          f"all_nvme_ms={total['nvme_us']/1000:.3f}")
    print("Models exclude overflow. MIN is clairvoyant. +8/+16 start empty and cap at 384.")
    print("Room = modeled observed misses minus MIN. Only whole segments have a lower bound.")
    print("First/repeat count prior misses in the segment. Seen counts cold IDs active on an earlier pass.")
    print("group     passes    active    cold cold/pass   nvme_ms modeled first repeat   seen   LRU    MIN   room  LRU+8  MIN+8 LRU+16 MIN+16")
    def line(label, s, passes):
        cold = f"{s['cold']/passes:.2f}" if passes else "n/a"
        print(f"{label:<9} {passes:6d} {s['active']:9d} {s['cold']:7d} {cold:>9} {s['nvme_us']/1000:9.2f} "
              f"{s['modeled']:7d} {s['first']:5d} {s['repeat']:6d} {s['seen']:6d} "
              f"{s['lru0']:5d} {s['min0']:6d} {room(s):6d} {s['lru8']:6d} {s['min8']:6d} "
              f"{s['lru16']:6d} {s['min16']:6d}")
    line("all", total, total["passes"])
    for rows, s in sorted(by_rows.items()):
        line(f"rows={rows}", s, s["passes"])
    for i, s in enumerate(layers):
        line(f"layer={i}", s, s["visits"])
    print("Reuse within next N passes, among modeled cold IDs. Unknown means the segment ended before N without a hit.")
    for n in WINDOWS:
        print(f"N={n} reused={total[f'reuse{n}']} unknown={total[f'censored{n}']} total={total['modeled']}")
    print("Largest positive miss differences per layer")
    for label, delta in (("observed-MIN", room), ("LRU-MIN", lambda s: s["lru0"] - s["min0"]),
                         ("MIN-MIN+8", lambda s: s["min0"] - s["min8"]),
                         ("MIN+8-MIN+16", lambda s: s["min8"] - s["min16"])):
        high = sorted(((delta(s), i) for i, s in enumerate(layers) if delta(s) > 0), reverse=True)
        print(label, " ".join(f"L{i}={d}" for d, i in high[:5]) or "none", f"total={delta(total)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, help="one complete rank-local binary trace")
    parser.add_argument("--quick", nargs=2, type=Path, metavar=("IDS", "RANK0_LOG"),
                        help="check Quick30 case boundaries and exclude golden checks")
    args = parser.parse_args()
    try:
        with args.trace.open("rb") as stream:
            frames = parse(stream)
        if args.quick:
            from tp2_quick_report import IDS_SHA, manifest, verified
            ids, log = args.quick
            groups = quick_groups(frames, log.read_text().splitlines(), manifest(verified(ids, IDS_SHA)))
            quick_report(groups)
            frames = [frame for group in groups.values() for frame in group]
        report(frames)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
