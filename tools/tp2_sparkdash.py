#!/usr/bin/env python3
r"""Create offline sparkDash 8K and 32K prefill inputs for tp2_bench.

Python 3.10+, Cargo, rustc and a C compiler. Supply local checkouts and the
DeepSeek-V4.1-Flash-1214 tokenizer.json pinned in tp2_speedbench.py. For example,

  python3 tools/tp2_sparkdash.py --sparkdash ../sparkDash --ds41-fast ../ds41-fast-v0.19.0 \
    --tokenizer tokenizer.json --output kernels/target/spark-inputs

Upstream uses fresh randomUUID() salts. Here --seed and --timestamp select a
reproducible UUIDv4 sequence. They never change the filler or add a chat date.
Each requested size is an estimate. Keep all tokens, including template overhead.

Use identical batch.ids on both ranks with --prefill-prompts PATH --spec-k 0
--decode-steps 7 --warmup-steps 0 --max-rows 16384 --pages 1536. On the default
inputs, 32K requests require two 16384-token chunks plus 20, 23 or 17 tokens.
Run python3 tools/tp2_sparkdash.py --report RANK0_LOG --ids batch.ids for raw
engine medians with an input check. Omit --ids for older logs.
The final golden case is separate. Individual sd*.ids inputs accept --prompt-file
with the same sizing. Fixed decode omits early EOS. This measures neither HTTP
TTFT nor sparkDash overhead-corrected throughput and omits any prior Quick run.
"""
import argparse
import hashlib
import json
import math
from statistics import median
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from tp2_speedbench import TOKENIZER_SHA, input_fnv64, labeled_prompts, prepare_front, verified

# https://github.com/MiaAI-Lab/sparkDash/tree/e9504e532b8b1c865bfe8314ee25dedd45d860a2/server/collectors
SOURCES = {
    "contextFill.js": "bc103ddfdacbf52ac848a010b106367bf6cea711144dc25a64b5727304fb2a17",
    "PrefillBench.js": "812a3d02c905079ac5e4df62c892a9486333873d55af065ba0a8554ba868bbda",
    "LlmStreaming.js": "8e853827866350391920ca949a462ab40697c5b3ffb5074958327eed0428026c",
}
# PrefillBench.js warmupPrefill(), calibrateOverhead() and repeatsForSize().
PLAN = (
    (("sdwarm", 512), ("sdwarm", 4096))
    + (("sdcal", 16),) * 3
    + (("sd8k", 8192),) * 3
    + (("sd32k", 32768),) * 3
)
DEFAULT_COUNTS = (529, 4113, 53, 46, 49, 8209, 8211, 8209, 32788, 32791, 32785)
DEFAULT_SHA = "46081958c8a2cbfa2d67d257dd2f8aee322230f5cba873c68b72901ef9ec9db6"
# Independent fixture from JSON.stringify on pinned JS prefillRequestBody outputs.
DEFAULT_REQUEST_SHA = "b22e51d8ac1fbff1c1b628583b3fc4047fda3c136e2d6dafc17cf1f20883b448"


def salt(seed: int, timestamp: int, index: int) -> str:
    data = f"sparkDash:{seed}:{timestamp}:{index}".encode("ascii")
    return str(uuid.UUID(bytes=hashlib.sha256(data).digest()[:16], version=4))


def load_template(root: Path) -> tuple[list[str], str, str]:
    # Read only data from the verified public collector. Never execute checkout JS.
    src = {name: verified(root / "server/collectors" / name, sha)
           for name, sha in SOURCES.items()}["contextFill.js"].decode()
    words = re.search(r'FILLER_WORDS\s*=\s*"([a-z ]+)"', src)
    header = re.search(r'const header = `([^`]+)`', src)
    footer = re.search(r'const footer = (".*?");', src)
    if not (words and header and footer):
        raise ValueError("missing sparkDash filler template")
    return words[1].split(), json.loads('"' + header[1] + '"'), json.loads(footer[1])


def prompt(template: tuple[list[str], str, str], target: int, nonce: str) -> str:
    words, header, footer = template
    header = header.replace("${salt}", nonce)
    # LlmStreaming.js estimateTokenCount uses JS Math.round for ASCII text.
    reserved = max(1, (len(header + footer) + 2) // 4)
    count = max(1, max(8, target) - reserved)
    # contextFill.js fillerText resets the same uint32 generator for every call.
    state = 0x2545F491
    filler = []
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        filler.append(words[(state >> 8) % len(words)])
    return header + " " + " ".join(filler) + footer


def request(text: str) -> str:
    # PrefillBench.js prefillRequestBody and LlmStreaming.js applyThinkingFlags(false).
    return json.dumps(dict(
        model="deepseek-v4.1-flash-1214", messages=[dict(role="user", content=text)],
        max_tokens=8, temperature=0, top_p=1, stream=True, stream_options=dict(include_usage=True),
        chat_template_kwargs=dict(enable_thinking=False, thinking=False, thinking_mode="disabled"),
    ), separators=(",", ":"))


def encode(front: Path, tokenizer: Path, requests: str) -> list[list[int]]:
    with tempfile.TemporaryDirectory(prefix="tp2-sparkdash-") as tmp:
        work = Path(tmp)
        prepare_front(front, work)
        (work / "tokenizer.json").write_bytes(verified(tokenizer, TOKENIZER_SHA))
        # Adapt only the Quick-specific assertion in the temporary encoder.
        main = work / "src/main.rs"
        source = main.read_text(encoding="utf-8")
        expected = "params.reasoning_effort != 75 || params.thinking_mode != 1"
        if source.count(expected) != 1:
            raise ValueError("tp2_speedbench encoder assertion changed")
        source = source.replace(expected, "params.reasoning_effort != 0 || params.thinking_mode != 0")
        main.write_text(source.replace("at Quick index", "at sparkDash index"), encoding="utf-8")
        result = subprocess.run(
            ["cargo", "run", "--offline", "--locked", "--quiet", "--release", "--target-dir", "target"],
            cwd=work, input=requests, stdout=subprocess.PIPE,
            encoding="utf-8", check=True,
        )
        return [json.loads(line) for line in result.stdout.splitlines()]


def write_batch(dest: Path, rows: list[list[int]], seed: int, timestamp: int) -> None:
    files = {}
    lines = []
    for i, ((label, _), ids) in enumerate(zip(PLAN, rows, strict=True)):
        if (not isinstance(ids, list) or not all(type(t) is int and 0 <= t < 129280 for t in ids)
                or ids[:2] != [0, 128803] or ids[-2:] != [128804, 128822]):
            raise ValueError(f"invalid chat tokens at sparkDash index {i}")
        data = (",".join(map(str, ids)) + "\n").encode("ascii")
        files[f"{label}_{i:02}.ids"] = data
        lines.append(label.encode("ascii") + b"|" + data)
    files["batch.ids"] = b"".join(lines)
    counts = tuple(map(len, rows))
    digest = hashlib.sha256(files["batch.ids"]).hexdigest()
    if (seed, timestamp) == (0, 0) and (counts != DEFAULT_COUNTS or digest != DEFAULT_SHA):
        raise ValueError(f"unexpected default inputs: counts={counts} sha256={digest}")
    dest.mkdir()
    for name, data in files.items():
        (dest / name).write_bytes(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {name}")
    print(f"seed={seed} timestamp={timestamp} token_counts={counts}")


def report(lines, ids: bytes | None = None) -> dict[str, tuple[float, float]]:
    """Return median milliseconds to first token and median tokens/s independently."""
    times = {"sd8k": [], "sd32k": []}
    rates = {"sd8k": [], "sd32k": []}
    prompts = labeled_prompts(ids) if ids is not None else None
    if prompts is not None and [name for name, _ in prompts] != [name for name, _ in PLAN]:
        raise ValueError("unexpected sparkDash input labels or order")
    expected = input_fnv64(prompts) if prompts is not None else None
    matched = False
    seen = 0
    for line in lines:
        if expected is not None and "TP2_STEP_CONFIG " in line:
            fields = dict(w.split("=", 1) for w in line.split() if "=" in w)
            if fields.get("input_fnv64") != expected:
                raise ValueError(f"sparkDash input ID missing or different, expected {expected}")
            matched = True
        if "BENCH_RESULT " not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line.split("BENCH_RESULT ", 1)[1]))
        name = fields.get("preset", "")
        if not name.startswith("pf_sd"):
            continue
        if seen >= len(PLAN):
            raise ValueError("multiple sparkDash runs in one log")
        label, target = PLAN[seen]
        if name != f"pf_{label}_{seen:02}" or fields.get("world_size") != "2" or fields.get("concurrency") != "1":
            raise ValueError(f"unexpected TP2 single-stream case {name} at index {seen}")
        count = int(fields.get("prefill_len", "0"))
        if prompts is not None and len(prompts[seen][1]) != count:
            raise ValueError(f"input length mismatch for {name}")
        seconds = float(fields.get("prefill_s", "0"))
        rate = float(fields.get("prefill_tok_s", "0"))
        # UUID salts change actual BPE lengths. A clipped nominal prompt is invalid.
        if not target < count < target + 64 or not (0 < seconds < math.inf and 0 < rate < math.inf):
            raise ValueError(f"invalid counts or timing for {name}")
        if label in times:
            times[label].append(1000 * seconds)
            rates[label].append(rate)
        seen += 1
    if seen != len(PLAN):
        raise ValueError(f"expected {len(PLAN)} sparkDash results, found {seen}")
    if expected is not None and not matched:
        raise ValueError("missing TP2_STEP_CONFIG input ID")
    return {label: (median(times[label]), median(rates[label])) for label in times}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sparkdash", type=Path, help="MiaAI-Lab/sparkDash at e9504e53")
    parser.add_argument("--ds41-fast", type=Path, help="ds41-fast v0.19.0 checkout")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, help="new directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timestamp", type=int, default=0, help="integer salt input, never wall time")
    parser.add_argument("--report", type=Path, help="summarize a single rank 0 log instead of generating inputs")
    parser.add_argument("--ids", type=Path, help="require the benchmark log to match this batch.ids file")
    args = parser.parse_args()
    inputs = (args.sparkdash, args.ds41_fast, args.tokenizer, args.output)
    try:
        if args.report:
            if any(inputs) or args.seed or args.timestamp:
                parser.error("--report cannot be combined with generation options")
            with args.report.open(encoding="utf-8") as log:
                for size, (ms, rate) in report(log, args.ids.read_bytes() if args.ids else None).items():
                    print(f"{size} samples=3 median_engine_ttft_ms={ms:.1f} median_engine_tok_s={rate:.2f}")
            return
        if args.ids:
            parser.error("--ids requires --report")
        if not all(inputs):
            parser.error("generation requires --sparkdash --ds41-fast --tokenizer --output")
        if args.output.exists():
            parser.error(f"output already exists: {args.output}")
        template = load_template(args.sparkdash)
        texts = [prompt(template, n, salt(args.seed, args.timestamp, i)) for i, (_, n) in enumerate(PLAN)]
        requests = "".join(request(text) + "\n" for text in texts)
        if (args.seed, args.timestamp) == (0, 0) and hashlib.sha256(requests.encode()).hexdigest() != DEFAULT_REQUEST_SHA:
            raise ValueError("default chat bodies differ from the pinned JavaScript collector")
        rows = encode(args.ds41_fast / "front", args.tokenizer, requests)
        write_batch(args.output, rows, args.seed, args.timestamp)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
