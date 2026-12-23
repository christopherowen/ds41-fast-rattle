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
sources = sorted((root / package / "src").glob("*.rt"))
bugs = [bug.split("\n=>\n") for bug in (root / "tests/mutants" / package).read_text().rstrip("\n").split("\n----\n")]
caught = 0


def trial():
    run = subprocess.run(["bazel", *startup, "run", *options, f"//{package}:{package}.dev"], cwd=root, capture_output=True, text=True)
    return run, [line.strip() for line in (run.stdout + run.stderr).splitlines() if line.startswith(("error", "    goal"))]


# Otherwise every bug would count as caught.
run, said = trial()
if run.returncode != 0:
    sys.exit(f"{package} fails without any bug: {said[0] if said else run.stderr[-500:]}")
try:
    source = None
    for old, new in bugs:
        counts = {file: file.read_text().count(old) for file in sources}
        if sum(counts.values()) != 1:
            sys.exit(f"{package} has this {sum(counts.values())} times: {old}")
        source = max(counts, key=counts.get)
        text = source.read_text()
        source.write_text(text.replace(old, new))
        run, said = trial()
        # Only a trial that ran and refused the proofs counts, and not one that couldn't start.
        source.write_text(text)
        found = run.returncode != 0 and bool(said)
        caught += found
        print("caught" if found else "MISSED", "|", new.strip().replace("\n", " / ")[:70], "|", said[0][:110] if said else "")
finally:
    if source:
        source.write_text(text)
print(f"{caught} of {len(bugs)} caught")
