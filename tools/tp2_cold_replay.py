#!/usr/bin/env python3
"""Compare TP2 demand with DS41_TP2_DECODE_SUPPORT off and on, offline.

Pass a complete Quick route trace, its verified prompt IDs and matching
rank-0 log. Requires Python 3.10+ and rustc. The two child processes start
from the same first observed residents (lowest IDs if shrunk, vacancies if
expanded). Both ignore inherited DS41_* overrides. Later requests retain
the modeled cache across the chronological split. The trace has no prompt
histograms. 'additions' models each observed new resident as two uses,
applying the repeat gate on short prompts and assuming no prompt pruning.
It cannot reconstruct prefill exactly. Results compare fixed-route counts.
Device timing and available memory require separate measurements.

With --compare-boot, train on the earlier requests only. Compare two fresh
starts on the held-out suffix, with identical slot counts and eviction
settings except for the ranked boot tiebreak on the trained side. Bypass
recorded initial masks and retain modeled admissions across the suffix.
In prior mode both sides use the same trained boot order and decode support,
isolating the initial support credits on the right.
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from tp2_quick_report import IDS_SHA, manifest, verified
from tp2_route_report import EXPERTS, LAYERS, entry_costs, parse, quick_groups

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kernels/target/tp2-cold-replay"


def build(path):
    # Both pure Rust libraries are local and have no third-party dependencies.
    deps = []
    for crate in ("mover-common", "mover-paging"):
        name = crate.replace("-", "_")
        lib = path / f"lib{name}.rlib"
        subprocess.run(["rustc", "--edition=2024", "-O", "--crate-type=lib", "--crate-name", name,
                        ROOT / crate / "src/lib.rs", *deps, "-o", lib], check=True)
        deps.extend(["--extern", f"{name}={lib}"])
    exe = path / "replay"
    subprocess.run(["rustc", "--edition=2024", "-O", Path(__file__).with_suffix(".rs"),
                    *deps, "-L", f"dependency={path}", "-o", exe], check=True)
    return exe


def payload(groups, lengths):
    # entry_costs requires continuous pinned admission within each prompt.
    if any(len(f.layers) != LAYERS for frames in groups.values() for f in frames):
        raise ValueError("incomplete layer data")
    observed = dict(entry_costs(groups))
    data = bytearray()
    last = None

    def mask(bits):
        data.extend(bits.to_bytes(EXPERTS // 8, "little"))

    for name, frames in groups.items():
        if not frames:
            raise ValueError(f"{name}: no decode frames")
        first = frames[0].layers
        if last is None:
            for layer in first:
                mask(layer.resident)
        if not 0 < lengths[name] <= 0xffffffff:
            raise ValueError(f"{name}: invalid prompt length")
        data.extend(struct.pack("<II", len(frames), lengths[name]))
        for i, layer in enumerate(first):
            mask(0 if last is None else layer.resident & ~(last[i].resident | last[i].active))
        for frame in frames:
            for layer in frame.layers:
                mask(layer.active)
        last = frames[-1].layers
    data.extend(struct.pack("<I", 0))
    return data, observed


def run(exe, args, data, count, enabled, initial=None, *, prior=False):
    if prior and (not enabled or not initial):
        raise ValueError("boot prior needs decode support and a ranked profile")
    env = {key: value for key, value in os.environ.items() if not key.startswith("DS41_")}
    env["DS41_TP2_DECODE_SUPPORT"] = str(int(enabled))
    if args.seeding == "additions":
        env["DS41_TP2_SHORT_SEED"] = "repeat"
    cmd = [exe, str(args.total_slots), str(args.loans), args.profile,
           str(args.smooth_ppm), str(args.ordered).lower(), args.seeding]
    if initial is not None:
        cmd.append("prior" if prior else "trained" if initial else "numeric")
        data = initial + data
    proc = subprocess.run(cmd, env=env, input=data, stdout=subprocess.PIPE, check=True)
    rows = [tuple(map(int, line.split())) for line in proc.stdout.splitlines()]
    if len(rows) != count or any(len(row) != 3 or min(row) < 0 for row in rows):
        raise ValueError("incomplete paging replay")
    return rows


def compare(exe, args, groups, lengths):
    n = len(groups)
    held = n // 2 if args.holdout is None else args.holdout
    if not 0 < held < n:
        raise ValueError("need at least one earlier and one held-out request")
    boot = getattr(args, "compare_boot", None)
    if boot:
        from tp2_boot_profile import encode, fit
        orders, steps, _ = fit(list(groups.values()), held)
        profile = encode(orders, n - held, steps)
        groups = dict(list(groups.items())[-held:])
        n = held
    data, observed = payload(groups, lengths)
    if boot == "prior":
        off, on = (run(exe, args, data, n, True, profile, prior=flag) for flag in (False, True))
    elif boot:
        off, on = (run(exe, args, data, n, boot == "support", order) for order in (b"", profile))
    else:
        off, on = (run(exe, args, data, n, flag) for flag in (False, True))
    print(f"slots={args.total_slots} loans={args.loans} profile={args.profile} smooth_ppm={args.smooth_ppm} "
          f"ordered={args.ordered} seeding={args.seeding} holdout={held}")
    print("Fixed recorded routes. Modeled admission and budgets. Not a wall-time estimate.")
    if boot == "prior":
        print("Both runs use trained boot and decode support. Pairs give DS41_TP2_BOOT_PRIOR off/on.")
    elif boot:
        print(f"Pairs give numeric/trained boot, eviction={boot}. Observed counts are from the original trace.")
    else:
        print("Pairs give DS41_TP2_DECODE_SUPPORT off/on. Observed counts are from the original trace.")
    names = list(groups)

    def report(label, indices):
        def sums(values):
            return tuple(sum(values[i][col] for i in indices) for col in range(3))

        cold0, layers0, seeds0 = sums(off)
        cold1, layers1, seeds1 = sums(on)
        counts = [observed[names[i]] for i in indices]
        print(f"{label} steps={sum(s['steps'] for s in counts)} observed={sum(s['cold'] for s in counts)} "
              f"cold={cold0}/{cold1} miss_layers={layers0}/{layers1} seeds={seeds0}/{seeds1} "
              f"fewer={cold0 - cold1}")

    for i, name in enumerate(names):
        report(name, [i])
    if not boot:
        report("earlier", range(n - held))
    report("held", range(n - held, n))
    if not boot:
        report("all", range(n))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--total-slots", type=int, required=True, help="base slots across all layers, excluding loans")
    p.add_argument("--loans", type=int, required=True, help="additional staging and workspace slots during decode")
    p.add_argument("--ordered", action=argparse.BooleanOptionalAction, default=True,
                   help="deliver all-hit callbacks in order, disable to model advisory hints only")
    p.add_argument("--seeding", choices=("none", "additions"), default="none")
    p.add_argument("--profile", choices=("routed", "entropy", "tail"), default="routed")
    p.add_argument("--smooth-ppm", type=int, default=0, help="add this value to each profile weight")
    p.add_argument("--holdout", type=int, help="final requests to report separately (default second half)")
    p.add_argument("--compare-boot", choices=("default", "support", "prior"),
                   help="compare numeric/calibrated boot, or isolate decaying credits on calibrated boot (prior)")
    args = p.parse_args()
    try:
        cases = manifest(verified(args.ids, IDS_SHA))
        with args.trace.open("rb") as stream:
            groups = quick_groups(parse(stream), args.log.read_text().splitlines(), cases)
        lengths = {k: len(tokens) for k, (_, tokens) in cases.items()}
        BUILD.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as path:
            compare(build(Path(path)), args, groups, lengths)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
