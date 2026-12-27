#!/usr/bin/env python3
r"""Build and compare two fixed 32,768-token English prose controls.

Save Project Gutenberg's plain text editions locally under BOOKS.
  https://www.gutenberg.org/cache/epub/1342/pg1342.txt  -> 1342.txt
  https://www.gutenberg.org/cache/epub/2701/pg2701.txt  -> 2701.txt
  python3 tools/tp2_natural.py --books BOOKS --ds41-fast ../ds41-fast-v0.19.0 \
    --tokenizer tokenizer.json --output prose.ids

On both ranks add --prefill-prompts prose.ids --max-rows 16384 --pages 1536
--spec-k 0 --decode-steps 7 --warmup-steps 0. Use separate rank 0 logs.
  python3 tools/tp2_natural.py --report CONTROL_R0_LOG [TRIAL_R0_LOG ...]
  Add --require-paired-trials to reject fallback on either trial prompt.

The timing is engine prefill through the first token. These public-domain
excerpts are local controls. The upstream ordinary-text inputs are unknown.
"""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from tp2_sparkdash import encode, request
from tp2_speedbench import input_fnv64, labeled_prompts

N = 32_768
BOOKS = (
    ("austen", "1342", "It is a truth universally acknowledged",
     "bffa2f9714cb07c00ecae83eaba7fcb444b37f25073068d8facc56c71f321b30"),
    ("melville", "2701", "Call me Ishmael.",
     "c74dcb2de63c9889dcaebdcb7365dcb7718fe4931771dd5d925bf330f0de3425"),
)
SHA = "30eaa9594d2edc81cf029344eea6cc835b51e3a404ee9716d5d84bfc166d2f14"
FNV = "c7451dcab5d53e4a"


def bodies(root):
    for _, book, start, digest in BOOKS:
        text = (root / f"{book}.txt").read_text(encoding="utf-8-sig")
        # Pin the relevant text independently of the edition's surrounding notices.
        at = text.index(start)
        excerpt = text[at:at + 200_000]
        if hashlib.sha256(excerpt.encode()).hexdigest() != digest:
            raise ValueError(f"unexpected edition for Project Gutenberg {book}")
        yield request(excerpt) + "\n"


def trim(row):
    # Keep the no-thinking user and assistant delimiters. No repeated filler.
    if len(row) < N or row[:2] != [0, 128803] or row[-2:] != [128804, 128822]:
        raise ValueError("expected a complete long chat request")
    return row[:N - 2] + row[-2:]


def batch(rows):
    data = "".join(name + "|" + ",".join(map(str, trim(row))) + "\n"
                   for (name, *_), row in zip(BOOKS, rows, strict=True)).encode("ascii")
    if hashlib.sha256(data).hexdigest() != SHA or input_fnv64(labeled_prompts(data)) != FNV:
        raise ValueError("unexpected natural-text token IDs")
    return data


def report(lines):
    names = [f"pf_{name}_{i:02}" for i, (name, *_) in enumerate(BOOKS)]
    seen = {}
    config = golden = 0
    admission = breakdown = None
    timing = []
    for line in lines:
        if "TP2_PREFILL_ADMISSION " in line:
            fields = dict(w.split("=", 1) for w in line.split() if "=" in w)
            if (admission is not None or fields["rank"] != "0" or fields["slot"] != "0"
                    or fields["start"] != "0" or fields["paired"] not in ("true", "false")):
                raise ValueError("invalid paired admission record")
            free, need = int(fields["min_mib"]), int(fields["required_mib"])
            admission = fields["paired"] == "true", free, need
            if not 0 <= free <= int(fields["local_mib"]) or need <= 0 or (admission[0] and free < need):
                raise ValueError("inconsistent paired admission budget")
        elif "TP2_PREFILL_TIMING " in line:
            fields = dict(w.split("=", 1) for w in line.split() if "=" in w)
            if fields["rank"] != "0" or fields["paired"] not in ("true", "false"):
                raise ValueError("invalid prefill timing record")
            timing.append(fields["paired"] == "true")
        elif "PREFILL_BREAKDOWN " in line:
            if breakdown is not None:
                raise ValueError("duplicate prefill breakdown")
            breakdown = dict(w.split("=", 1) for w in line.split() if "=" in w)
        if "TP2_STEP_CONFIG " in line:
            cfg = dict(w.split("=", 1) for w in line.split() if "=" in w)
            if cfg.get("rank") != "0" or cfg.get("input_fnv64") != FNV:
                raise ValueError("expected a matching rank 0 natural-text log")
            config += 1
        if "SPEC_EXACT_VS_K0 PASS (65/65 " in line and "name=golden_exact" in line:
            golden += 1
        if "BENCH_RESULT " not in line:
            continue
        body, _, tokens = line.split("BENCH_RESULT ", 1)[1].partition(" tokens=")
        fields = dict(w.split("=", 1) for w in body.split() if "=" in w)
        name = fields["preset"]
        if name == "golden_exact":
            if admission is not None:
                raise ValueError("paired admission on golden replay")
            timing, breakdown = [], None
            continue
        expected = dict(world_size="2", concurrency="1", prefill_len=str(N), spec_k="0", warmup_rounds="0", warmup_steps="0",
                        decode_steps="7", emitted_tokens="7", length_policy="fixed")
        if name in seen or any(fields.get(k) != v for k, v in expected.items()):
            raise ValueError(f"duplicate or incompatible result for {name}")
        ids = json.loads(tokens)
        if not isinstance(ids, list) or len(ids) != 8 or not all(type(t) is int and 0 <= t < 129280 for t in ids):
            raise ValueError(f"bad output IDs for {name}")
        seconds, rate = float(fields["prefill_s"]), float(fields["prefill_tok_s"])
        # Account for the reported four decimal places of time and two of throughput.
        if not (0 < seconds < math.inf and 0.005 < rate < math.inf
                and (seconds - 0.00005) * (rate - 0.005) <= N <= (seconds + 0.00005) * (rate + 0.005)):
            raise ValueError(f"inconsistent prefill timing for {name}")
        schedule = "unknown"
        if admission is not None:
            paired, free, need = admission
            if breakdown is None or int(breakdown["chunks"]) != (1 if paired else 2):
                raise ValueError(f"{name}: admission and executed chunks disagree")
            if timing and timing != ([True] if paired else [False, False]):
                raise ValueError(f"{name}: admission and timed passes disagree")
            schedule = ("paired" if paired else "fallback") + f" min_mib={free} required_mib={need}"
        elif timing and any(timing):
            raise ValueError(f"{name}: missing paired admission")
        elif breakdown is not None and int(breakdown["chunks"]) == 2:
            schedule = "sequential"
        if breakdown is not None and breakdown["preset"] != name:
            raise ValueError(f"{name}: wrong prefill breakdown")
        seen[name] = seconds, rate, ids, schedule
        admission, breakdown, timing = None, None, []
    if config != 1 or golden != 1 or list(seen) != names:
        raise ValueError("need one complete run in the original prompt order and a passing golden replay")
    return seen


def compare(first, other):
    for name, (_, _, expected, _) in first.items():
        for i, (a, b) in enumerate(zip(expected, other[name][2], strict=True)):
            if a != b:
                raise ValueError(f"{name} first difference at token {i}, {a} vs {b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("books", "ds41-fast", "tokenizer", "output"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--report", nargs="+", type=Path)
    parser.add_argument("--require-paired-trials", action="store_true")
    args = parser.parse_args()
    inputs = (args.books, args.ds41_fast, args.tokenizer, args.output)
    try:
        if args.require_paired_trials and (not args.report or len(args.report) < 2):
            parser.error("--require-paired-trials needs control and trial logs")
        if args.report and not any(inputs):
            first = None
            for path in args.report:
                with path.open(encoding="utf-8") as log:
                    cases = report(log)
                if first is None:
                    first = cases
                else:
                    compare(first, cases)
                for name, (seconds, rate, ids, schedule) in cases.items():
                    print(f"{path} {name} schedule={schedule} prefill_s={seconds:.4f} tok_s={rate:.2f} ids={ids}")
                    if args.require_paired_trials and cases is not first and not schedule.startswith("paired "):
                        raise ValueError(f"{path} {name}: wanted paired, got {schedule}")
        elif all(inputs) and not args.report:
            data = batch(encode(args.ds41_fast / "front", args.tokenizer, "".join(bodies(args.books))))
            with args.output.open("xb") as out:
                out.write(data)
            print(f"{args.output} sha256={SHA} input_fnv64={FNV}")
        else:
            parser.error("use --report alone or supply all four generation options")
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
