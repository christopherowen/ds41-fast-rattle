#!/usr/bin/env python3
"""Check inlined tensor-map acquisitions in generated ds41_prefill.ptx.

Run after generating PTX. The CPU interpreter treats all proxy fences as
no-ops. This checks instruction presence in each entry, not control flow,
issuing lanes, or GPU cache behavior.
"""
import argparse
import re
from pathlib import Path


ENTRIES = ("up_by_sm_1152", "up_team", "up_96")
ACQUIRE = re.compile(
    r"\bfence\.proxy\.tensormap::generic\.acquire\.sys\s+"
    r"\[\s*%[\w$]+\s*\]\s*,\s*(?:128|0x80)\s*;"
)
COPY = re.compile(r"\bcp\.async\.bulk\.tensor\.2d\.")
HINT = re.compile(r"\bprefetch\.tensormap\b")


def check(text):
    text = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', " ", text, flags=re.S)
    # Functions can follow the last entry. Do not count their instructions.
    parts = re.split(r"(?m)^\s*(?:\.visible\s+|\.weak\s+)?(?=\.(?:entry|func)\b)", text)
    entries = [(m[1], body) for body in parts if (m := re.match(r"\.entry\s+([\w$]+)", body))]
    for name in ENTRIES:
        matches = [(symbol, body) for symbol, body in entries if name in symbol]
        if len(matches) != 1:
            raise ValueError(f"{name} expected one entry, found {len(matches)}")
        symbol, body = matches[0]
        acquired, copies = len(ACQUIRE.findall(body)), len(COPY.findall(body))
        if acquired < 2 or copies < 4:
            raise ValueError(f"{symbol} has {acquired} system acquisitions and {copies} tensor loads")
        if name == "up_by_sm_1152" and HINT.search(body):
            raise ValueError(f"{symbol} still prefetches a rewritten map")
        yield f"{symbol}  acquisitions={acquired} tensor_loads={copies}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path, nargs="?", default=Path("kernels/prefill/ds41_prefill.ptx"))
    args = parser.parse_args()
    try:
        for report in check(args.ptx.read_text()):
            print(report)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
