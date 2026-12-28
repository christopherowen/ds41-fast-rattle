#!/usr/bin/env python3
"""Reads tables and writes blocks with ds41-fast's code and with the port, and compares every call.

    run.py FOLDER KIND [COUNT] [SEED]

FOLDER holds `libdisk.so`, `original`, `original_cancels` (see `build.sh`) and `disk_run` (the ported one). KIND is
`same`, for scripts that go well on the stand-in for io_uring, `broken`, for scripts in which one thing goes wrong,
`plain`, without the stand-in: then a container that refuses io_uring shows what is left, or `files`, for the tests in
`mover-disk/tests/files.rs`, whose program is `files` in FOLDER. COUNT scripts are made from SEED on."""
import collections, os, random, re, subprocess, sys, tempfile, time

folder, kind = os.path.abspath(sys.argv[1]), sys.argv[2]
rounds, seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 10, int(sys.argv[4]) if len(sys.argv) > 4 else 1
top = os.environ.get("DISK_TMP", "/tmp")

def script(r, lines):
    out, written = [], set()
    while len(out) < lines:
        pick = r.randrange(10)
        if pick < 5:
            count = r.choice([0, 1, 3, 7, 8, 9, 40, 300, 511, 512, 513, 1200])
            out.append(f"{r.choice(['read', 'pipe'])} {count} {r.randrange(2)}")
        elif pick == 5: out.append(f"odd {r.randrange(3)}")
        elif pick == 6:
            block = r.randrange(20); written.add(block); out.append(f"put {block} {4096 * r.choice([1, 7, 32, 256])}")
        elif pick == 7: block = r.randrange(20); written.add(block); out.append(f"erase {block}")
        elif pick == 8: out.append("sync")
        elif written or r.random() < 0.1:
            first = r.choice(sorted(written)) if written else 0
            count = 1
            while first + count in written and r.random() < 0.8: count += 1
            # Now and then one block more, which nobody has written.
            out.append(f"get {first} {count + (r.random() < 0.1 and first + count < 24)}")
    return out

def run(program, lines, seed, settings):
    place = tempfile.mkdtemp(prefix="disk-", dir=top)
    os.link(f"{top}/table", f"{place}/table")
    with open(f"{place}.script", "w") as f: f.write("\n".join(lines) + "\n")
    env = dict(os.environ)
    if kind != "plain":
        env |= {"LD_PRELOAD": f"{folder}/libdisk.so", "DISK_ROOT": place + "/", "DISK_SEED": str(seed),
        "DISK_TRACE": f"{place}/trace", **settings}
    try: done = subprocess.run([f"{folder}/{program}", place, str(seed), f"{place}.script"], env=env,
        capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: done = subprocess.CompletedProcess([], None, "too late", "")
    trace = open(f"{place}/trace").read().splitlines() if os.path.exists(f"{place}/trace") else []
    file = open(f"{place}/kv/rank0.kv", "rb").read()[17 << 20:] if os.path.exists(f"{place}/kv/rank0.kv") else b""
    subprocess.run(["rm", "-rf", place, f"{place}.script"])
    return done, settle(trace, done.stdout), file

def settle(trace, said):
    """The calls for the table until the file for conversations is opened, and all from "begin" to "end". Threads read
    blocks in any order, and once one of them is wrong, some of the others may not be read any more. The port waits 8 ms at a
    time for what the original waits for in one call, so waits in a row that ask for nothing new count as one."""
    waits = re.compile("enter submit=0 wait=[1-9]").match
    trace = [line for before, line in zip([""] + trace, trace) if not (waits(before) and waits(line))]
    opening = next((i for i, line in enumerate(trace) if line.startswith("open kv")), len(trace))
    begin = trace.index("begin") if "begin" in trace else len(trace)
    end = trace.index("end") if "end" in trace else len(trace)
    out, some, refused = trace[:opening], [], False
    for line in trace[begin:end] + ["end"]:
        if line.startswith("line "): refused = f"{line}: refused" in said
        if line.startswith("pread") and "staging" in line: some += [line] * (not refused); continue
        out += sorted(some) + [line]; some = []
    return out

def failed_early(trace): return any(line.startswith("FAIL") for line in trace[:trace.index("begin")])

def same_results(one, two):
    """After a failure the two may have counted other batches."""
    return one == two or kind == "broken" and re.sub("batches.*", "", one) == re.sub("batches.*", "", two)

def only_more_refused(one, two):
    """Whether the original refuses more than the port, and that is all. After a stray answer to its probe it may take a
    late one for a stray answer to a read, and then it doesn't read any more."""
    pairs = list(zip(one.splitlines(), two.splitlines()))
    return all(a == b or a.replace("refused", "well") == b or a.startswith("batches") for a, b in pairs)

bad, calls, early, ends = 0, 0, 0, collections.Counter()
def failed(seed, why, *more):
    global bad
    bad += 1
    print(f"script {seed}: {why}")
    for text in more: print("    " + "\n    ".join(str(text).strip().splitlines()[-6:]))

if not os.path.exists(f"{top}/table"): subprocess.run([f"{folder}/original", top], check=True)
whats = {"setup": 1, "register": 1, "mmap": 2, "open": 1, "enter": 40, "partial": 30, "intr": 30, "again": 30,
    "eio": 900, "short": 900, "twice": 900, "stranger": 900,
         "stuck": 900, "dead": 900, "pread": 6, "pwrite": 20, "fdatasync": 2,
    "half_pread": 6, "half_pwrite": 20, "eintr": 20}
if kind == "files":
    env = dict(os.environ, LD_PRELOAD=f"{folder}/libdisk.so", DISK_ROOT=f"{os.path.abspath(top)}/", DISK_SLOW="1")
    each = ("setup", "register", "mmap", "enter", "partial", "intr", "eio", "short", "twice", "stranger", "stuck",
        "dead")
    runs = [([], "")]
    runs += [(["readers_share_the_work"], f"{what}:{nth}") for what in each for nth in (1, 3, 16, 90, 700, 1500, 3000)]
    runs += [(["another_buffer"], what) for what
        in ("dead:90", "dead:700", "dead:1100", "busy:14", "busy:15", "busy:16")]
    runs += [(["many_small_batches"], what) for what in ("stuck:88", "stuck:97", "stuck:110")]
    for seed, (names, what) in enumerate(runs, seed0):
        settings = env | {"DISK_SEED": str(seed)} | ({"DISK_FAIL": what} if what else {})
        command = [f"{folder}/files", *names, "--nocapture"]
        done = subprocess.run(command, env=settings, capture_output=True, text=True, timeout=120)
        ends[" ".join(re.findall(r"lost: \w+, \w+", done.stdout))] += 1
        if done.returncode != 0 or "WRONG" in done.stdout: failed(seed, what, done.stdout, done.stderr)
    print(f"{len(runs)} runs, {bad} bad. The readers' ends: {dict(ends)}")
    sys.exit(bad != 0)
for seed in range(seed0, seed0 + rounds):
    r = random.Random(seed)
    lines, settings, what = script(r, 14), {"DISK_SLOW": str(seed % 2)}, ""
    if kind == "broken":
        what = list(whats)[seed % len(whats)]
        settings["DISK_FAIL"] = f"{what}:{r.randrange(1, whats[what] + 1) if r.random() < 0.7 else 1}"
    # Whether fillers help is a matter of time, so on a busy computer the two may find different answers.
    for _ in range(5):
        (one, first, blocks), (two, second, others) = (run(program, lines, seed, settings) for program
            in ("original_cancels" if kind == "broken" else "original", "disk_run"))
        if one.stdout.split("\n")[0] == two.stdout.split("\n")[0]: break
    calls += len(first) * (kind != "plain")
    if kind == "broken": ends[f"{what} {'hit' if any(line.startswith('FAIL') for line in second) else 'missed'}"] += 1
    if one.returncode != 0 or two.returncode != 0:
        failed(seed, f"{settings} ends {one.returncode} and {two.returncode}", one.stdout + one.stderr,
        two.stdout + two.stderr)
    elif "WRONG" in one.stdout + two.stdout:
        failed(seed, f"{settings} wrong calls",
        *(line for line in (one.stdout + "--\n" + two.stdout).splitlines() if "WRONG" in line or line == "--"))
    elif what == "stranger" and first != second and failed_early(second) and only_more_refused(one.stdout, two.stdout):
        early += 1
    elif not same_results(one.stdout, two.stdout):
        both = zip(one.stdout.splitlines(), two.stdout.splitlines())
        failed(seed, f"{settings} other results", "\n".join(f"{a} | {b}" for a, b in both if a != b))
    # If the probe fails, then both begin again without fillers, but the port cancels the probe's reads first. And it
    # doesn't try to register the room alone if the kernel refuses to take it together with the page for fillers.
    elif kind == "broken" and failed_early(second) and what in ("register", "twice", "stranger", "stuck", "dead"):
        early += 1
    elif first != second:
        at = next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))
        failed(seed, f"{settings} other calls from {at} of {len(first)} and {len(second)} on",
            "\n".join(first[max(0, at - 1):at + 4]), "\n".join(second[max(0, at - 1):at + 4]))
    elif blocks != others: failed(seed, "other blocks in the file")
    if os.environ.get("DISK_SAY"):
        for program, lines_of in (("original", first), ("ported", second)):
            open(f"{os.environ['DISK_SAY']}/{seed}.{program}", "w").write("\n".join(lines_of))
more = f", {early} failed at the start and were compared by their results. {dict(ends)}" if ends else ""
print(f"{rounds} scripts ({kind}), {calls} calls of the original compared, {bad} differences{more}")
sys.exit(bad != 0)
