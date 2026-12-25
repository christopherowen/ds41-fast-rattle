#!/usr/bin/env python3
"""mutants.py CRATE OUT: puts one bug at a time into `mover-disk`, `mover-ring` or `mover`, and expects a check to fail.

tests/mutants/CRATE has the bugs. For `mover` these are in what connects the ranks and uses the ring. OUT is the folder
that `verbs/build.sh`, `disk/build.sh` or `four.sh` filled. Run this in a copy of the tree, where `cargo --offline`
works. MUTANTS=A,B,C takes only these bugs. For `mover`, REAL has the first three arguments of `real.sh`."""
import os, pathlib, re, shutil, signal, subprocess, sys

root = pathlib.Path(__file__).resolve().parent.parent.parent
crate, out = sys.argv[1], os.path.abspath(sys.argv[2])
target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", root / crate / "target")) / "release"
programs, script = {"mover-disk": (["disk_run"], "disk/run.py"), "mover-ring": (["ring_rank"], "verbs/run.py"),
    "mover": (["mover", "ringed", "traced"], "four.py")}[crate]
checks = {"mover-disk": ["same 12 1", "files", "broken 60 1"],
    "mover-ring": ["library cables", "ported 12 1", "same 2 1", "apart 6 1", "broken 30 1", "ported 12 1 cables",
        "same 2 1 cables", "maps.py 20000", "broken 27 1 cables", "late 32 0 cables", "late 8 0",
        "behind 8 1 cables", "behind 4 1", "after 4 0 cables", "after 4 0", "lost 12 1 cables"],
    "mover": ["start 2", "wrong", "misfit", "exam"]}[crate]
how = ["oxide", "build", "--arch", "sm_121a"] if crate == "mover" else ["build", "--offline", "--release"]
tried = ["test", "--lib"] if crate == "mover" else ["test", "--offline", "--release"]
bugs = [bug.split("\n=>") for bug in (root / "tests/mutants" / crate).read_text().rstrip("\n").split("\n----\n")]
some = os.environ.get("MUTANTS", ",".join(map(str, range(1, len(bugs) + 1)))).split(",")

def run(*command, patience=600, **more):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        **more) as running:
        try: said = running.communicate(timeout=patience)
        except subprocess.TimeoutExpired:
            os.killpg(running.pid, signal.SIGKILL)
            return subprocess.CompletedProcess(command, 1, "it never ends", "")
        return subprocess.CompletedProcess(command, running.returncode, *said)

def put(file, to):
    """A program that still runs can't be written to, but it can make way."""
    pathlib.Path(to).unlink(missing_ok=True)
    shutil.copy(file, to)

def build():
    # On a busy machine the compiler alone may take longer than any test.
    done = run("cargo", *how, patience=None, cwd=root / crate)
    if done.returncode != 0: return done.stderr
    for program in programs: put(target / program, f"{out}/{program}")

def check():
    """What fails first, or nothing."""
    tests = run("cargo", *tried, "--no-run", patience=None, cwd=root / crate)
    if tests.returncode != 0: sys.exit(tests.stderr)
    tests = run("cargo", *tried, cwd=root / crate)
    if tests.returncode != 0: return "tests: " + " ".join(re.findall(r"^test (\S+) \.\.\. FAILED", tests.stdout, re.M))
    if crate == "mover-disk":
        files = [file for file in (target / "deps").glob("files-*") if file.suffix == ""]
        put(max(files, key=os.path.getmtime), f"{out}/files")
    for words in checks:
        if words.startswith("maps.py"):
            put(target / "map_table", f"{out}/map_table")
            done = run("python3", root / "tests/trace/verbs/maps.py", f"{out}/maps", f"{out}/map_table", *words.split()[1:])
        else: done = run(root / "tests/trace" / script, out, *words.split())
        if done.returncode != 0:
            lines = [line.strip()[:160] for line in done.stdout.splitlines() if line.strip() and not line.startswith("ok ")]
            return f"{words}: " + " / ".join(lines[:2])
    if crate == "mover":
        done = run(root / "tests/trace/real.sh", *os.environ["REAL"].split(), f"{out}/traced", out, "--show", "1")
        if done.returncode != 0:
            # Without a difference one of the programs has stopped, and says why at its end.
            last = " / ".join(line.strip()[:160] for line in done.stderr.strip().splitlines()[-2:])
            return "real.sh: " + (" ".join(re.findall(r"^\S+: [-+].*", done.stdout, re.M))[:100] or last)

def twice():
    """What fails, or nothing. On a computer with too much to do a ring may run out of time, so it has to fail twice in a row."""
    whys = []
    for _ in range(3):
        if not (why := check()): return whys and f"UNSURE, not each time: {whys[0]}"
        if check(): return why
        whys.append(why)
    return f"UNSURE, not each time: {whys[0]}"

caught = 0
if trouble := build() or twice(): sys.exit(f"it fails without any bug: {trouble}")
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
        why = twice()
    finally: found[0].write_text(text)
    unsure = bool(why) and why.startswith("UNSURE"); caught += bool(why) and not unsure
    print(number, "unsure" if unsure else "caught" if why else "MISSED", "|", " / ".join(line.strip() for line in new.splitlines())[:90]
        or "gone: " + old.strip().splitlines()[0][:80], "|", why or "", flush=True)
build()
print(f"{caught} of {len(some)} caught")
