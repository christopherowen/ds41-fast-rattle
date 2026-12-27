#!/usr/bin/env python3
"""Extract the exact embedded MoE cubin or isolate arithmetic declarations for AnTT."""
import argparse
import json
from pathlib import Path
import re

from ptxas import CUBIN, crates

ROOT = Path(__file__).resolve().parent.parent
SYMBOL = b"split_experts_1152_early"
DECLS = {
    "tp_exec/proofs/Equivalence.antt": [
        "tp2-block-origin", "tp2-window-local",
        "w2-strip-fits", "w2-strip-unique", "tp2-clock-slot-unique",
        "tp2-hit-word-fits", "tp2-hit-pass-unique",
        "tp2-group4-ticket-unique", "tp2-group4-tail-disjoint",
        "tp2-pipe-hint-bounds", "tp2-pipe-hint-unique", "tp2-pipe-scale-offset", "tp2-pipe-cursor-disjoint",
        "tp2-strip-w13-load", "tp2-strip-w2-load", "tp2-wave-task-order",
        "tp2-stride-up-uniform", "tp2-stride-down-uniform",
        "tp2-stride-up-byte", "tp2-stride-down-byte", "tp2-stride-disjoint",
    ],
    "paging/proofs/Loan.antt": [
        "agreed-slot-reclaim", "agreed-slot-unique", "tp2-loan-stage-bounds",
        "tp2-tail-plane-fits", "tp2-tail-page-unique",
        "tp2-refill-prefix-untouched", "tp2-refill-split-work",
        "tp2-wave-append", "tp2-wave-page-unique",
    ],
    "engram/proofs/Runs.antt": [
        "tp2-sector-covers", "tp2-sector-minimal", "tp2-sector-isolated",
    ],
}


def moe(data):
    matches = {blob for _, parts in crates(data) for kind, blob in parts
               if kind == CUBIN and blob.startswith(b"\x7fELF") and SYMBOL in blob}
    if len(matches) != 1:
        raise ValueError(f"found {len(matches)} distinct embedded cubins containing {SYMBOL.decode()}")
    return matches.pop()


def standalone():
    # These arithmetic declarations use no Rattle-generated
    # types. Keep their source and proof terms byte-for-byte, including omega.
    blocks = ["mod AstraArithmetic where",
              "from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌<◌, ◌≤◌",
              "from std.Path use ◌≡◌", ""]
    for path, names in DECLS.items():
        text = (ROOT / path).read_text()
        for name in names:
            start = text.index(f"pub {name} : ")
            body = text[start:].split("\n\n", 1)[0].rstrip()
            if not re.search(rf"^{re.escape(name)} .*=", body, re.M) or "omega" not in body:
                raise ValueError(f"unexpected proof layout for {name}")
            blocks.extend([body, ""])
    return "\n".join(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    cubin = commands.add_parser("cubin")
    cubin.add_argument("binary", type=Path)
    cubin.add_argument("destination", type=Path)
    proofs = commands.add_parser("proofs")
    proofs.add_argument("destination", type=Path, help="new scratch project directory")
    args = parser.parse_args()
    dest = args.destination
    if args.command == "cubin":
        image = moe(args.binary.read_bytes())
        with dest.open("xb") as f:
            f.write(image)
        print(f"extracted {len(image)} bytes from {args.binary} to {dest}")
    else:
        contents = standalone()
        dest.mkdir()
        (dest / "antt-project.json").write_text(json.dumps(dict(name="AstraArithmetic", src=".")) + "\n")
        (dest / "Lib.antt").write_text(contents)
        print(f"isolated {sum(map(len, DECLS.values()))} arithmetic lemmas in {dest}/Lib.antt")


if __name__ == "__main__":
    main()
