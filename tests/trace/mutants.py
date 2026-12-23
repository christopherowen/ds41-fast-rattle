#!/usr/bin/env python3
"""mutants.py CRATE OUT: puts one bug at a time into `mover-disk` or `mover-ring`, and expects a check to fail.

tests/mutants/CRATE has the bugs. OUT is the folder that `verbs/build.sh` or `disk/build.sh` filled. Run this in a copy of the tree,
where `cargo --offline` works. MUTANTS=A-B takes some of the bugs only."""
import os, pathlib, re, shutil, subprocess, sys

root = pathlib.Path(__file__).resolve().parent.parent.parent
crate, out = sys.argv[1], os.path.abspath(sys.argv[2])
target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", root / crate / "target")) / "release"
program, script = {"mover-disk": ("disk_run", "disk"), "mover-ring": ("ring_rank", "verbs")}[crate]
checks = {"mover-disk": ["same 12 1", "files", "broken 57 1"], "mover-ring": ["ported 6 1", "same 2 1", "broken 28 1"]}[crate]
bugs = [bug.split("\n=>") for bug in (root / "tests/mutants" / crate).read_text().rstrip("\n").split("\n----\n")]
first, last = map(int, os.environ.get("MUTANTS", f"1-{len(bugs)}").split("-"))

def run(*command, **more):
    try: return subprocess.run(command, capture_output=True, text=True, timeout=900, **more)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(command, 1, "it never ends", "")

def build():
    done = run("cargo", "build", "--offline", "--release", cwd=root / crate)
    if done.returncode != 0: return done.stderr
    shutil.copy(target / program, out)

def check():
    """What fails first, or nothing."""
    tests = run("cargo", "test", "--offline", "--release", cwd=root / crate)
    if "could not compile" in tests.stderr: sys.exit(tests.stderr)
    if tests.returncode != 0: return "tests: " + " ".join(re.findall(r"^test (\S+) \.\.\. FAILED", tests.stdout, re.M))
    if crate == "mover-disk":
        files = [file for file in (target / "deps").glob("files-*") if file.suffix == ""]
        shutil.copy(max(files, key=os.path.getmtime), f"{out}/files")
    for words in checks:
        done = run(root / "tests/trace" / script / "run.py", out, *words.split())
        if done.returncode != 0: return f"{words}: " + next((line.strip()[:100] for line in done.stdout.splitlines() if line), "")

caught = 0
if trouble := build() or check(): sys.exit(f"it fails without any bug: {trouble}")
for number, (old, new) in list(enumerate(bugs, 1))[first - 1:last]:
    new = new.removeprefix("\n")
    found = [file for file in sorted((root / crate / "src").rglob("*.rs")) if old in file.read_text()]
    if len(found) != 1 or found[0].read_text().count(old) != 1: sys.exit(f"{number}: {crate} has this in {found}: {old}")
    text = found[0].read_text()
    try:
        found[0].write_text(text.replace(old, new))
        if trouble := build(): sys.exit(f"{number}: this doesn't compile: {trouble}")
        why = check()
    finally: found[0].write_text(text)
    caught += why is not None
    print(number, "caught" if why else "MISSED", "|", " / ".join(line.strip() for line in new.splitlines())[:90] or "gone: " + old.strip().splitlines()[0][:80], "|", why or "", flush=True)
build()
print(f"{caught} of {last - first + 1} caught")
