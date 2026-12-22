#!/usr/bin/env python3
"""mutants.py PACKAGE [BAZEL-OPTION...]: puts one bug at a time into PACKAGE, and expects its proofs to fail.

tests/mutants/PACKAGE has the bugs. A bug that the proofs accept is one that changes no result, or shows
that a contract says too little. A failure alone doesn't show that the contract is what refused it, because
the proofs also name the code's steps, so read the goal that failed.
"""
import os
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
package, options = sys.argv[1], sys.argv[2:]
startup = [f"--output_user_root={os.environ['BAZEL_ROOT']}"] if "BAZEL_ROOT" in os.environ else []
source = root / package / "src/lib.rt"
bugs = [bug.split("\n=>\n") for bug in (root / "tests/mutants" / package).read_text().rstrip("\n").split("\n----\n")]
text = source.read_text()
caught = 0
try:
    for old, new in bugs:
        if text.count(old) != 1:
            sys.exit(f"{package} has this {text.count(old)} times: {old}")
        source.write_text(text.replace(old, new))
        run = subprocess.run(["bazel", *startup, "run", *options, f"//{package}:{package}.dev"], cwd=root, capture_output=True, text=True)
        said = [line.strip() for line in (run.stdout + run.stderr).splitlines() if line.startswith(("error", "    goal"))]
        # Only a trial that ran and refused the proofs counts, and not one that couldn't start.
        found = run.returncode != 0 and bool(said)
        caught += found
        print("caught" if found else "MISSED", "|", new.strip().replace("\n", " / ")[:70], "|", said[0][:110] if said else "")
finally:
    source.write_text(text)
print(f"{caught} of {len(bugs)} caught")
