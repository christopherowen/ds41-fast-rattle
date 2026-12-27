"""Validate an independent built-in TP2 calibration trace before training.

The synthetic suite rotates a fixed prose fragment and fills the other
categories with seeded token IDs. It is calibration data, never Quick output.
"""
from tp2_quick_report import read_bench
from tp2_route_report import matched_groups
from tp2_speedbench import input_fnv64

MASK = (1 << 64) - 1
GOLDEN = [0, 671, 6102, 294, 8760, 344]
PROSE = GOLDEN[1:] + [
    11111, 16, 660, 270, 3584, 294, 3980, 14, 270, 7213, 6102, 769, 1047, 270, 5463, 14092, 294, 270, 3924,
    734, 5218, 14, 5389, 305, 7267, 1988, 362, 260, 1606, 1014, 16, 11111, 344,
]


def builtin_cases(width, seed):
    """Mirror tp2_bench.rs. The logged fingerprint checks every ID and label."""
    if not 64 <= width <= 16384 or not 0 <= seed <= MASK:
        raise ValueError("invalid built-in prompt width or seed")
    cases = {}
    for index in range(30):
        category = ("code", "prose", "structured", "qa")[index % 4]
        if category == "prose":
            # prose_prompt uses i in 1..len, so the first rotated ID is offset+1.
            tokens = [0] + [PROSE[(index * 5 + i) % len(PROSE)] for i in range(1, width)]
        else:
            state = ((seed + 0x5B30 + index * 1997) * 0x9E3779B97F4A7C15 & MASK) ^ 0xBF58476D1CE4E5B9
            tokens = []
            for _ in range(width):
                state ^= state >> 12
                state ^= state << 25 & MASK
                state ^= state >> 27
                tokens.append(1000 + (state * 0x2545F4914F6CDD1D & 0xffffffff) % 28000)
        cases[f"sb30_{category}_{index:02}"] = (category, tokens)
    rows = [(name, tokens) for name, (_, tokens) in cases.items()]
    # Built-in mode hashes the full label and separate sentinel, unlike file mode.
    return cases, input_fnv64(rows + [("golden_exact", GOLDEN)])


def check_overlap(calibration, scored):
    """Reject shared 24-token spans and complete shorter prompt matches."""
    def windows(cases, width):
        for _, ids in cases.values():
            for start in range(len(ids) - width + 1):
                yield tuple(ids[start:start + width])

    for left, right in ((calibration, scored), (scored, calibration)):
        for _, ids in left.values():
            if len(ids) < 24 and (not ids or tuple(ids) in windows(right, len(ids))):
                raise ValueError("calibration and scored inputs share a short prompt")
    if not set(windows(calibration, 24)).isdisjoint(windows(scored, 24)):
        raise ValueError("calibration and scored inputs share a 24-token span")


def builtin_groups(frames, lines, scored, seed=42):
    rows = [dict(word.split("=", 1) for word in line.split() if "=" in word)
            for line in lines if "BENCH_RESULT " in line and "preset=sb30_" in line]
    if not rows:
        raise ValueError("missing built-in benchmark results")
    width = int(rows[0]["prefill_len"])
    cases, digest = builtin_cases(width, seed)
    limit = int(rows[0]["decode_steps"])
    if not 1 <= limit <= 16384 or any(row.get("length_policy", "fixed") != "fixed" for row in rows):
        raise ValueError("expected a fixed-length built-in calibration run")
    records = read_bench(lines, cases, "synthetic", digest, limit)
    groups = matched_groups(frames, lines, cases, records)
    check_overlap(cases, scored)
    print(f"synthetic_inputs={len(cases)} seed={seed} width={width} input_fnv64={digest} "
          f"scored_inputs={len(scored)} shared_24_token_spans=0 excluded_golden_passes=2")
    return groups, {name: len(tokens) for name, (_, tokens) in cases.items()}
