#!/usr/bin/env python3
"""mutants.py CRATE OUT: puts one bug at a time into `mover-disk`, `mover-ring`, `mover-kinds` or `mover`, and expects a
check to fail. `mover-sorted` has those of the mover's `kinds.rs`, for which `sorted.py` is the check.

tests/mutants/CRATE has the bugs. For `mover` these are in what connects the ranks and uses the ring. OUT is the folder
that `verbs/build.sh`, `disk/build.sh` or `four.sh` filled, or `build.sh` for `mover-sorted`. For `mover-kinds` it has
`kinds_diff` and `sort_diff`. Run this in a copy of the tree, where `cargo --offline` works. MUTANTS=A,B,C takes only
these bugs. FIRST=CHECK runs that check first, the one that most likely finds these bugs. LAST=FILE has what earlier runs
said, and each bug's first check is the one that found it then. If that finds nothing, all others run as well.

For `mover`, REAL has the first three arguments of `real.sh` at a switch, and REAL_CABLES those for a ring of cables. Some
bugs only show in one of them. PLAIN has the arguments of `run.sh` and the traces of ds41-fast that it made with them, with
`{rank}` in the names of packs and traces: the stand-in for the ring notes each question to it, and the real one doesn't.

A check that isn't through after PATIENCE seconds, or 600, has failed. That only counts if it ends in time without the
bug right after it: the computer may just have too much to do. The first line says how long each took without a bug."""
import os, pathlib, re, shutil, signal, subprocess, sys, time

root = pathlib.Path(__file__).resolve().parent.parent.parent
name, out = sys.argv[1], os.path.abspath(sys.argv[2])
crate = "mover" if name == "mover-sorted" else name
target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", root / crate / "target")) / "release"
programs, script = {"mover-disk": (["disk_run"], "disk/run.py"), "mover-ring": (["ring_rank"], "verbs/run.py"),
    "mover-kinds": (["kinds_table", "sort_table"], None),
    "mover-sorted": (["sorted"], "sorted.py"), "mover": (["mover", "ringed", "traced"], "four.py")}[name]
checks = {"mover-disk": ["same 12 1", "files", "broken 60 1"],
    "mover-ring": ["library cables", "ported 12 1", "same 2 1", "apart 6 1", "broken 30 1", "ported 12 1 cables",
        "same 2 1 cables", "maps.py 20000", "broken 27 1 cables", "late 32 0 cables", "late 8 0",
        "behind 8 1 cables", "behind 4 1", "after 4 0 cables", "after 4 0", "lost 12 1 cables", "silent 16 0 cables"],
    "mover-kinds": ["kinds_diff 6000 1", "sort_diff 200 1"],
    "mover-sorted": [f"{out}/sorted 0"], "mover": ["start 2", "early", "wrong", "misfit", "exam", "exam cables"]}[name]
how = ["oxide", "build", "--arch", "sm_121a"] if crate == "mover" else ["build", "--offline", "--release"]
tried = ["test", "--lib"] if crate == "mover" else ["test", "--offline", "--release"]
bugs = [bug.split("\n=>") for bug in (root / "tests/mutants" / name).read_text().rstrip("\n").split("\n----\n")]
os.environ["HASTE"] = "1"  # `sorted.py` ends with the first failure
first = os.environ.get("FIRST")  # the check that most likely finds these bugs
last_time = {}  # for a bug, as it is printed, the check that found it
for line in open(os.environ["LAST"]) if "LAST" in os.environ else ():
    if found := re.match(r"\d+ caught \| (.*) \| ([\w. ]+?): ", line): last_time[found[1]] = found[2]
some = os.environ.get("MUTANTS", ",".join(map(str, range(1, len(bugs) + 1)))).split(",")

NEVER = "it never ends"
took = {}

def run(*command, patience=int(os.environ.get("PATIENCE", 600)), **more):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        **more) as running:
        try: said = running.communicate(timeout=patience)
        except subprocess.TimeoutExpired:
            os.killpg(running.pid, signal.SIGKILL)
            return subprocess.CompletedProcess(command, 1, NEVER, "")
        return subprocess.CompletedProcess(command, running.returncode, *said)

def last(done):
    """The last two lines that a command said."""
    return " / ".join(line.strip()[:160] for line in (done.stdout + done.stderr).strip().splitlines()[-2:])

def timed(words, *command, **more):
    """Runs a check, and notes how long it took."""
    start = time.time()
    done = run(*command, **more)
    took[words] = f"{words} {time.time() - start:.0f} s"
    return done

def put(file, to):
    """A program that still runs can't be written to, but it can make way."""
    pathlib.Path(to).unlink(missing_ok=True)
    shutil.copy(file, to)

def build():
    # On a busy machine the compiler alone may take longer than any test.
    done = run("cargo", *how, patience=None, cwd=root / crate)
    if done.returncode != 0: return done.stderr
    for program in programs: put(target / program, f"{out}/{program}")

def said(old, new):
    """A bug in one line."""
    return " / ".join(line.strip() for line in new.splitlines())[:90] or "gone: " + old.strip().splitlines()[0][:80]

def check(only=None):
    """What fails first, or nothing. `only` is the one check that has to run."""
    if name != "mover-sorted":
        tests = run("cargo", *tried, "--no-run", patience=None, cwd=root / crate)
        if tests.returncode != 0: sys.exit(tests.stderr)
    if crate == "mover-disk":
        files = [file for file in (target / "deps").glob("files-*") if file.suffix == ""]
        put(max(files, key=os.path.getmtime), f"{out}/files")
    every = ["tests"] * (name != "mover-sorted") + checks + ["real.sh", "real.sh cables", "run.sh"] * (name == "mover")
    every.sort(key=lambda words: words != first)
    for words in every if only is None else [only]:
        if why := one(words): return f"{words}: {why}"

def one(words):
    """What is wrong in this check, or nothing."""
    if words == "tests":
        tests = timed("tests", "cargo", *tried, cwd=root / crate)
        if tests.returncode == 0: return
        return " ".join(re.findall(r"^test (\S+) \.\.\. FAILED", tests.stdout, re.M)) or last(tests)
    if words in ("real.sh", "real.sh cables"):
        cables = words != "real.sh"
        traces = f"{out}/{'at_cables' if cables else 'at_switch'}"
        os.makedirs(traces, exist_ok=True)
        done = timed(words, root / "tests/trace/real.sh", *os.environ["REAL_CABLES" if cables else "REAL"].split(),
            f"{out}/traced", traces, "--show", "1", env={**os.environ, "CABLES": "1" if cables else ""})
        if done.returncode != 0:
            # Without a difference one of the programs has stopped, and says why at its end. `ranks.py` prints that.
            return " ".join(re.findall(r"^\S+: [-+].*", done.stdout, re.M))[:100] or last(done)
        done = timed("again.py", "python3", root / "tests/trace/again.py", f"{traces}/ring_rust.{{rank}}.txt")
        return done.returncode and "again.py says " + " / ".join(done.stdout.splitlines()[:2])[:160]
    if words == "run.sh":
        built, obj, pack, original = os.environ["PLAIN"].split()
        done = timed("run.sh", "python3", root / "tests/trace/ranks.py", "bash", root / "tests/trace/run.sh", built, obj,
            pack, f"{out}/plain.{{rank}}.txt", f"{out}/traced")
        if done.returncode != 0: return last(done)
        done = timed("compare.py", "python3", root / "tests/trace/compare.py", original, f"{out}/plain.{{rank}}.txt",
            "--show", "1")
        return done.returncode and (" ".join(re.findall(r"^\S+: [-+].*", done.stdout, re.M))[:100] or last(done))
    if words.startswith("maps.py"):
        put(target / "map_table", f"{out}/map_table")
        done = timed(words, "python3", root / "tests/trace/verbs/maps.py", f"{out}/maps", f"{out}/map_table",
            *words.split()[1:])
    elif crate == "mover-kinds":
        which, *how_many = words.split()
        done = timed(words, f"{out}/{which}", *how_many, f"{out}/{which.replace('diff', 'table')}")
    else: done = timed(words, root / "tests/trace" / script, out, *words.split())
    if done.returncode != 0:
        lines = [line.strip()[:160] for line in done.stdout.splitlines() if line.strip() and not line.startswith("ok ")]
        return " / ".join(lines[:2]) or "it failed"

def twice():
    """What fails, or nothing. On a computer with too much to do a ring may run out of time, so it has to fail twice in a row."""
    whys = []
    for _ in range(3):
        if not (why := check()): return whys and f"UNSURE, not each time: {whys[0]}"
        # The words of a check may have a colon, but none has one with a space behind it.
        if check(why.split(": ")[0]): return why
        whys.append(why)
    return f"UNSURE, not each time: {whys[0]}"

def without_it(why):
    """How the check that never ended with a bug goes now, without it. The source has no bug any more."""
    if trouble := build(): sys.exit(f"this doesn't compile without a bug: {trouble}")
    words = why.removesuffix(f": {NEVER}")
    if trouble := check(words): return f"UNSURE, without the bug too: {trouble}"
    return f"{why}, and without the bug: {took[words]}"

def place(number):
    """The file that a bug goes into, the line that it replaces and what it puts there."""
    old, new = bugs[number - 1]
    found = [file for file in sorted((root / crate / "src").rglob("*.rs")) if old in file.read_text()]
    if len(found) != 1 or found[0].read_text().count(old) != 1:
        sys.exit(f"{number}: {crate} has this in {found}: {old}")
    return found[0], old, new.removeprefix("\n")

caught = 0
places = {number: place(number) for number in map(int, some)}
if trouble := build() or twice(): sys.exit(f"it fails without any bug: {trouble}")
print("without a bug:", ", ".join(took.values()), flush=True)
for number, (file, old, new) in places.items():
    text = file.read_text()
    try:
        file.write_text(text.replace(old, new))
        if trouble := build(): sys.exit(f"{number}: this doesn't compile: {trouble}")
        first = last_time.get(said(old, new), os.environ.get("FIRST"))
        why = twice()
    finally: file.write_text(text)
    if why and why.endswith(NEVER) and not why.startswith("UNSURE"): why = without_it(why)
    unsure = bool(why) and why.startswith("UNSURE"); caught += bool(why) and not unsure
    print(number, "unsure" if unsure else "caught" if why else "MISSED", "|", said(old, new), "|", why or "", flush=True)
build()
print(f"{caught} of {len(some)} caught")
