#!/usr/bin/env python3
"""mutants.py CRATE OUT: puts one bug at a time into `mover-disk` or `mover-ring`, and expects a check to fail.

tests/mutants/CRATE has the bugs. OUT is the folder that `verbs/build.sh` or `disk/build.sh` filled. Run this in a copy
of the tree, where `cargo --offline` works. MUTANTS=A,B,C takes only these bugs."""
import os, pathlib, re, shutil, signal, subprocess, sys

root = pathlib.Path(__file__).resolve().parent.parent.parent
crate, out = sys.argv[1], os.path.abspath(sys.argv[2])
target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", root / crate / "target")) / "release"
program, script = {"mover-disk": ("disk_run", "disk"), "mover-ring": ("ring_rank", "verbs")}[crate]
checks = {"mover-disk": ["same 12 1", "files", "broken 60 1"],
    "mover-ring": ["ported 12 1", "same 2 1", "apart 6 1", "broken 28 1"]}[crate]
bugs = [bug.split("\n=>") for bug in (root / "tests/mutants" / crate).read_text().rstrip("\n").split("\n----\n")]
some = os.environ.get("MUTANTS", ",".join(map(str, range(1, len(bugs) + 1)))).split(",")

def run(*command, **more):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        **more) as running:
        try: said = running.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            os.killpg(running.pid, signal.SIGKILL)
            return subprocess.CompletedProcess(command, 1, "it never ends", "")
        return subprocess.CompletedProcess(command, running.returncode, *said)

def put(file, to):
    """A program that still runs can't be written to, but it can make way."""
    pathlib.Path(to).unlink(missing_ok=True)
    shutil.copy(file, to)

def build():
    done = run("cargo", "build", "--offline", "--release", cwd=root / crate)
    if done.returncode != 0: return done.stderr
    put(target / program, f"{out}/{program}")

def check():
    """What fails first, or nothing."""
    tests = run("cargo", "test", "--offline", "--release", cwd=root / crate)
    if "could not compile" in tests.stderr: sys.exit(tests.stderr)
    if tests.returncode != 0: return "tests: " + " ".join(re.findall(r"^test (\S+) \.\.\. FAILED", tests.stdout, re.M))
    if crate == "mover-disk":
        files = [file for file in (target / "deps").glob("files-*") if file.suffix == ""]
        put(max(files, key=os.path.getmtime), f"{out}/files")
    for words in checks:
        done = run(root / "tests/trace" / script / "run.py", out, *words.split())
        if done.returncode != 0:
            return f"{words}: " + next((line.strip()[:100] for line in done.stdout.splitlines() if line), "")

caught = 0
if trouble := build() or check(): sys.exit(f"it fails without any bug: {trouble}")
for number in map(int, some):
    old, new = bugs[number - 1]
    new = new.removeprefix("\n")
    found = [file for file in sorted((root / crate / "src").rglob("*.rs")) if old in file.read_text()]
    if len(found) != 1 or found[0].read_text().count(old) != 1:
        sys.exit(f"{number}: {crate} has this in {found}: {old}")
    text = found[0].read_text()
    try:
        found[0].write_text(text.replace(old, new))
        if trouble := build(): sys.exit(f"{number}: this doesn't compile: {trouble}")
        why = check()
    finally: found[0].write_text(text)
    caught += why is not None
    print(number, "caught" if why else "MISSED", "|", " / ".join(line.strip() for line in new.splitlines())[:90]
        or "gone: " + old.strip().splitlines()[0][:80], "|", why or "", flush=True)
build()
print(f"{caught} of {len(some)} caught")
