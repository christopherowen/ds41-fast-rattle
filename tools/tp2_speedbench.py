#!/usr/bin/env python3
"""Import the frozen Speedbench Quick prompts for tp2_bench using ds41-fast's chat frontend.

Run with Python 3.10+, Cargo, rustc and a C compiler. All inputs are local.
The output matches the Quick request inputs. The benchmark still measures fixed-length
in-process decoding and does not replicate SSE timing, EOS handling, probes or sentinels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

# https://github.com/knapcio/speedbench/tree/e95a638b5f92d26cc0724e7941abb8053cde3e20
PROMPTS_SHA = "07dc37be5a53d2681d462412fc5f94c69540e7c20233eee84df8f6b7118b73e2"
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522
TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
# ds41-fast v0.19.0, 471610fe77aff7ff2f3ef688c1e1d73629370e08
FRONT_SHA = "2e04c9d293c19b8201494c3136f323936b5cfdbb9d7bda66cba2826357a77e48"
IDS_SHA = "ee3d71e47c096068498a3b4193bdbebcc6587bc6546509d546e3d409ac362b8e"
CATEGORIES = {"agentic": 4, "longctx": 4, "multilingual": 4, "prose": 8, "code": 6, "structured": 4}

# Run the exact streaming request parser and tokenizer without starting a server or engine.
ENCODER = r"""
fn main() -> Result<(), String> {
    let tok = tokenizer1214::BpeTokenizer1214::from_hf_json(Path::new("tokenizer.json"))?;
    if !tok.eos_matches_engine()
        || tok.encode_literal_bpe("The capital of France is") != [671, 6102, 294, 8760, 344] {
        return Err("tokenizer failed the TP2 France probe".into());
    }
    for (i, line) in std::io::stdin().lines().enumerate() {
        let req = parse_json(&line.map_err(|e| e.to_string())?)?;
        let (params, encoded, images, schema) = prepare_chat_with_vision_and_schema(&req, true)?;
        if params.reasoning_effort != 75 || params.thinking_mode != 1 || !images.is_empty() || schema.is_some() {
            return Err(format!("unexpected chat settings at Quick index {i}"));
        }
        println!("{:?}", tok.encode_prompt(&encoded));
    }
    Ok(())
}
"""


def labeled_prompts(ids: bytes) -> list[tuple[str, list[int]]]:
    """Read canonical labeled files generated here or by tp2_sparkdash."""
    rows = []
    for line in ids.decode().splitlines():
        label, words = line.split("|", 1)
        tokens = [int(word) for word in words.split(",")]
        if not label or any(not 0 <= token < 129280 for token in tokens):
            raise ValueError(f"invalid labeled input at index {len(rows)}")
        rows.append((label.strip().lower(), tokens))
    return rows


def input_fnv64(rows) -> str:
    """Check for accidental input skew across logs. Same framing as step.rs."""
    digest = 0xcbf29ce484222325
    for label, tokens in rows:
        name = label.encode()
        data = struct.pack("<I", len(name)) + name + struct.pack(f"<I{len(tokens)}I", len(tokens), *tokens)
        for byte in data:
            digest = ((digest ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return f"{digest:016x}"


def verified(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path} has SHA256 {actual}, expected {expected}")
    return data


def quick_prompts(root: Path) -> list[dict]:
    data = verified(root / "prompts/speedbench-v1.json", PROMPTS_SHA)
    # speedbench/prompts.py select() and run.py plan() retain the original file order.
    prompts = [p for p in json.loads(data)["prompts"] if p.get("quick")]
    categories = [p["category"] for p in prompts]
    if len(prompts) != 30 or {c: categories.count(c) for c in categories} != CATEGORIES:
        raise ValueError("unexpected Quick category mix")
    return prompts


def request(prompt: dict) -> str:
    # run.py build_body() defaults. v0.19.0 reads effort at the top level only.
    body = dict(model="deepseek-v4.1-flash-1214", messages=prompt["messages"], stream=True,
                max_tokens=160, temperature=0.0, stream_options={"include_usage": True})
    if prompt.get("tools"):
        body["tools"] = prompt["tools"]
    body["chat_template_kwargs"] = {"reasoning_effort": "low"}
    return json.dumps(body)


def prepare_front(front: Path, work: Path) -> None:
    # Verify every compilation input before building the temporary frontend. No edits
    # to the checkout, no dynamically loaded engine, no external Cargo dependencies.
    paths = [p.relative_to(front) for p in (front / "src").glob("*.rs")]
    paths.extend(map(Path, ("Cargo.toml", "Cargo.lock", "build.rs", "img/decode.c", "img/vendor/stb_image.h")))
    fingerprint = hashlib.sha256()
    for path in sorted(paths):
        data = (front / path).read_bytes()
        fingerprint.update(path.as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
        dest = work / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    if fingerprint.hexdigest() != FRONT_SHA:
        raise ValueError(f"{front} must match ds41-fast v0.19.0 (frontend SHA256 {fingerprint.hexdigest()})")
    main = work / "src/main.rs"
    source = main.read_text(encoding="utf-8").replace("\nfn main() {", "\nfn server_main() {", 1)
    main.write_text("#![allow(dead_code)]\n" + source + ENCODER, encoding="utf-8")


def labeled(prompts: list[dict], output: str) -> bytes:
    lines = []
    for prompt, line in zip(prompts, output.splitlines(), strict=True):
        ids = json.loads(line)
        if (not isinstance(ids, list) or not all(type(t) is int and 0 <= t < 129280 for t in ids)
                or ids[:1] != [0] or ids[-2:] != [128804, 128821] or 128803 not in ids):
            raise ValueError(f"invalid chat tokens for {prompt['id']}")
        lines.append(prompt["category"] + "|" + ",".join(map(str, ids)) + "\n")
    return "".join(lines).encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speedbench", type=Path, required=True, help="knapcio/speedbench checkout")
    parser.add_argument("--ds41-fast", type=Path, required=True, help="ds41-fast v0.19.0 checkout")
    parser.add_argument("--tokenizer", type=Path, required=True, help="DeepSeek-V4.1-Flash-1214 tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="new category|ids file")
    args = parser.parse_args()
    try:
        prompts = quick_prompts(args.speedbench)
        tokenizer = verified(args.tokenizer, TOKENIZER_SHA)
        with tempfile.TemporaryDirectory(prefix="tp2-speedbench-") as tmp:
            work = Path(tmp)
            prepare_front(args.ds41_fast / "front", work)
            (work / "tokenizer.json").write_bytes(tokenizer)
            result = subprocess.run(
                ["cargo", "run", "--offline", "--locked", "--quiet", "--release", "--target-dir", "target"],
                cwd=work, input="".join(request(p) + "\n" for p in prompts), stdout=subprocess.PIPE,
                encoding="utf-8", check=True,
            )
            data = labeled(prompts, result.stdout)
        digest = hashlib.sha256(data).hexdigest()
        if digest != IDS_SHA:
            raise ValueError(f"Quick token SHA256 {digest} differs from the verified {IDS_SHA}")
        with args.output.open("xb") as file:
            file.write(data)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"{args.output}  prompts={len(prompts)} sha256={digest}")
    print("Use the same file on both ranks with --speedbench-30 --speedbench-prompts PATH "
          "--decode-steps 159 --warmup-steps 0 --max-rows 8192")
    print("Quick inputs only. Fixed-length engine timings omit upstream warmup, sentinels and streaming.")


if __name__ == "__main__":
    main()
