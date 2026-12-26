#!/usr/bin/env python3
"""Build the four extra Speedbench Quick warmup prompts for --speedbench-session.

Use the same public Speedbench, ds41-fast v0.19.0 and Flash-1214 tokenizer
as tp2_speedbench.py. The server normally sees a fresh UUID on the long
warmup. This offline control freezes that salt for reproducible token IDs.
The runner handles probes, scored requests and sentinels separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import tp2_speedbench as quick


# knapcio/speedbench e95a638b5f92d26cc0724e7941abb8053cde3e20
FILES = {
    "speedbench/__init__.py": "83c7a4da836a051a8db88550d2febbcbdc3eadacb879b0fb31ead4794dc7987b",
    "speedbench/prompts.py": "b41b8accaca8218d31823c978ee69d2aec51ca28b7ac6c07f406451f7f63d0bb",
    "speedbench/longdoc.py": "a6965730e266622297624746e85c9eddaf08186a6eaf59b42ce3db141185509b",
    "speedbench/client.py": "d5e40aaeafb98ff260a83ffb1c3616d9384f95cc96e012d108fecb3454d1b4ed",
    "tools/build_prompts.py": "f64d75f60326e624c2f00b92387994b4e74f45fc7d5319f17fff11a50fb6fad9",
}
RUN_SHA = "54c98e2f771b282148740703137b56459572909492f8f9e94519e807a2a5cb96"
SESSION_SHA = "b266dffe78da9cb5650f1f741be49ad238c4e0af9d793e2ed868876dd33b00ff"
LABELS = ("warm0", "warm1", "warm2", "long")

# Run only the verified copies. Isolated Python ignores PYTHONPATH,
# user packages and site hooks. longdoc._builder also loads a file by path.
DOCUMENTS = r"""
import json
import subprocess
import sys
sys.path.append(".")
from speedbench import longdoc, prompts

def count(url, model, text, headers=None):
    # v0.19.0 /tokenize accepts the raw prompt fallback, including BOS.
    data = json.dumps({"prompt": text}) + "\n"
    result = subprocess.run(["target/release/ds41-serve"], input=data,
                            text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout)["count"]

longdoc.count_tokens = count
# run.py prepare() uses 3.6 chars/token. Fix a UUIDv4 from Random(4242).
doc, n, ok = longdoc.sized(None, None, 8192, 3.6, seed=4242,
                          salt="warm-up 21bade026a6a4768b2ed66ffdcc99396", tol=0.05)
if not ok or not n:
    raise ValueError("long warmup did not converge")
print(json.dumps([*prompts.WARMUP, longdoc.messages(doc, longdoc.QUESTIONS[0])]))
"""

# Reuse the original /tokenize handler for sizing and the chat encoder for
# final IDs. Neither path starts an engine or opens a socket.
COUNT = r"""
        if req.get("prompt").is_some() {
            let reply = handle_parsed_tokenize(&tok, 1 << 20, req);
            println!("{}", reply.split_once("\r\n\r\n").ok_or("invalid tokenize reply")?.1);
            continue;
        }
"""


def prepare(root: Path, work: Path) -> None:
    quick.quick_prompts(root)
    quick.verified(root / "speedbench/run.py", RUN_SHA)
    for name, expected in FILES.items():
        data = quick.verified(root / name, expected)
        dest = work / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)


def requests(messages: list) -> str:
    lines = []
    for name, conversation in zip(LABELS, messages, strict=True):
        body = json.loads(quick.request({"messages": conversation}))
        body["max_tokens"] = 1 if name == "long" else 64
        lines.append(json.dumps(body) + "\n")
    return "".join(lines)


def generate(speedbench: Path, front: Path, tokenizer: Path) -> bytes:
    with tempfile.TemporaryDirectory(prefix="tp2-quick-session-") as tmp:
        work = Path(tmp)
        prepare(speedbench, work)
        (work / "tokenizer.json").write_bytes(quick.verified(tokenizer, quick.TOKENIZER_SHA))
        quick.prepare_front(front, work)
        main = work / "src/main.rs"
        source = main.read_text(encoding="utf-8")
        marker = "        let (params, encoded, images, schema) = prepare_chat_with_vision_and_schema(&req, true)?;"
        if source.count(marker) != 1:
            raise ValueError("tp2_speedbench chat encoder changed")
        main.write_text(source.replace(marker, COUNT + marker), encoding="utf-8")
        subprocess.run(["cargo", "build", "--offline", "--locked", "--quiet", "--release", "--target-dir", "target"],
                       cwd=work, check=True)
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", DOCUMENTS],
                                cwd=work, text=True, stdout=subprocess.PIPE, check=True)
        encoded = subprocess.run([work / "target/release/ds41-serve"], cwd=work,
                                 input=requests(json.loads(result.stdout)), text=True,
                                 stdout=subprocess.PIPE, check=True)
        labels = [dict(category=name, id=name) for name in LABELS]
        data = quick.labeled(labels, encoded.stdout)
        if hashlib.sha256(data).hexdigest() != SESSION_SHA:
            raise ValueError("unexpected Quick session token IDs")
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speedbench", type=Path, required=True)
    parser.add_argument("--ds41-fast", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        data = generate(args.speedbench, args.ds41_fast / "front", args.tokenizer)
        rows = quick.labeled_prompts(data)
        with args.output.open("xb") as dest:
            dest.write(data)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        parser.error(str(e))
    print(f"{args.output} lengths={','.join(str(len(ids)) for _, ids in rows)} "
          f"fnv64={quick.input_fnv64(rows)} sha256={SESSION_SHA}")


if __name__ == "__main__":
    main()
