#!/usr/bin/env python3
"""Lets four processes fetch rows of the Engram from made-up tables, and compares them with what ds41-fast would give.

    run.py PROGRAMS FOLDER KIND [COUNT] [SEED]

PROGRAMS holds `libibverbs.so.1` (tests/trace/verbs), `libdisk.so` (tests/trace/disk), `files` (files.cpp) and
`engram_rank` of `mover-engram`. FOLDER gets the tables, which take 300 MB on a disk for each of the two kinds. In a file
system in memory, with pages of 64 KiB, that is 5 GB.

- `right` runs COUNT scripts that should end well, with other tables, sizes of the cache and delays. `io_uring` is a
  stand-in too. With CLOCKS=1 it says of each script at which fetch a rank was latest, and why.
- `mover` is like `right` with `engram_disk` of `mover`, which has the memory of the GPU too. `libcuda.so.1` stands in
  for CUDA, and `libkernel.so` does what the kernel would do.
- `broken` lets something go wrong in one rank, and looks at how all of them end.
- `memory` looks at the memory of ranks that read COUNT times as many rows as their caches keep.
- `gpu` is `right` followed by the two kernels on one GPU. Only the ranks get the stand-ins, not `gpu`.

With REAL_DISK=1, `right` and `gpu` read FOLDER with the system's `io_uring`. A container may not have that."""
import hashlib, os, random, re, shutil, struct, subprocess, sys, time

programs, top, kind = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
count, seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 6, int(sys.argv[5]) if len(sys.argv) > 5 else 1
UNLIKE, ALL, HASH = 1500, 9000, "engram_hash_meta_1214.bin"
VOCABULARY, PAD = 129280, 2
# What is run, and the bytes of a row in what it writes.
program, row = ("engram_disk", 512) if kind == "mover" else ("engram_rank", 264)

def table(folder, layer, rank): return f"{folder}/engram_L{layer}_rank{rank}.bin"

def make(version):
    """Tables for tokens of a made-up text, much of which is there several times."""
    folder = f"{top}/version{version}"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    r = random.Random(version)
    text = [r.choice([r.randrange(VOCABULARY), r.randrange(40), VOCABULARY - 1]) for _ in range(UNLIKE)]
    fours = [[text[at - back] if at >= back else PAD for back in range(4)] for at in range(UNLIKE)]
    while len(fours) < ALL:
        at = r.randrange(UNLIKE)
        fours += fours[at:min(at + r.randrange(1, 400), UNLIKE)]
    with open(f"{folder}/fours", "wb") as f:
        for four in fours[:ALL]: f.write(struct.pack("<4I", *four))
    subprocess.run([f"{programs}/files", "make", folder, str(version), "7"], check=True)
    return folder

def blocks(rows):
    """`blocks` of mover/src/engram/fours.rs."""
    if rows <= 2048: return [(0, rows)]
    each = (rows + 3) // 4
    step = -(-each // -(-each // 2304))
    ends = [min((q + 1) * each, rows) for q in range(4)]
    return [(at, min(at + step, end)) for q, end in enumerate(ends) for at in range(q * each, end, step)]

def first_batch(rows): return (rows // 2 + 64 if rows < 12288 else rows * 563 // 1000) // 128 * 128

def some(r, rows): return r.randrange(ALL - rows + 1)

def decode(r):
    """A pass of slots that write, and what the drafter thinks comes next."""
    rows = r.choice([1, 1, 2, 5, 16, 17, 64, 191, 192, r.randrange(1, 193)])
    at, out = some(r, rows), []
    if r.random() < 0.8: out.append(f"ahead {at} {rows}")
    out.append(f"fetch 1 {at} {rows}")
    if r.random() < 0.5: out.append(f"ahead {some(r, 8)} 8")
    return out + [f"fetch 14 {at} {rows}"]

def chunks(r):
    """A prompt in chunks. The rows of the next one are asked for before each, and decode passes may come between."""
    sizes = [r.choice([128, 192, 193, 640, 1500, 2048]) for _ in range(r.choice([2, 3, 4]))]
    at, out = some(r, sum(sizes)), []
    for place, rows in enumerate(sizes):
        if place + 1 < len(sizes): out.append(f"ahead {at + rows} {sizes[place + 1]}")
        out += prompt(r, rows, at)
        if r.random() < 0.3: out += decode(r)
        at += rows
    return out

def prompt(r, rows, at=None):
    shared = rows >= 640
    if at is None: at = some(r, rows)
    first = first_batch(rows) if rows >= 7168 else 0
    halves = [(0, first), (first, rows)] if first else [(0, rows)]
    out = [f"ahead {at} {rows}"] if r.random() < 0.4 else []
    out.append(f"begin {at} {rows} {first} {int(shared)}")
    for layer in 1, 14:
        # Other slots may write before each layer of a prompt that has stopped.
        for _ in range(r.choice([0, 0, 1, 3])): out += decode(r)
        if r.random() < 0.05: break
        out += [f"fetch {layer} {at + start + a} {b - a}" for start, end in halves for a, b in blocks(end - start)]
    return out + ["end"]

def script(seed, long=True):
    r, out = random.Random(seed), []
    out += chunks(r)
    for _ in range(12): out += decode(r) if r.random() < 0.6 else prompt(r, r.choice([1, 5, 192, 193, 639, 640, 641,
        1023, 2048, 2049, r.randrange(1, 3000)]))
    if long: out += prompt(r, r.choice([7168, 7169, 8001]))
    return out + decode(r)

def ring(folder, lines, seed, settings={}, each={}, folders={}, wait=300, look=None):
    """Four ranks. Returns what each said, how it ended (`None` if it never did), what it wrote, and how long the last
    one took to end after the first one had failed. `look` sees the processes ten times a second, and no rows."""
    place = f"{top}/run{seed}"
    shutil.rmtree(place, ignore_errors=True)
    os.makedirs(place)
    with open(f"{place}/script", "w") as f: f.write("\n".join(lines) + "\n")
    port, running = 12000 + (os.getpid() * 131 + seed * 257) % 20000, []
    for rank in range(4):
        env = dict(os.environ, RING_SEA=f"{place}/sea", RING_RANK=str(rank), RING_SEED=str(seed),
            LD_LIBRARY_PATH=programs, DISK_ROOT=f"{top}/", DISK_SEED=str(seed + rank))
        env |= disk | settings | {"ENGRAM_CLOCK": f"{place}/clock{rank}"} | each.get(rank, {})
        out = open(f"{place}/said{rank}", "w")
        running.append(subprocess.Popen([f"{programs}/{program}", str(rank), str(port), folders.get(rank, folder),
            f"{place}/script", "/dev/null" if look else f"{place}/out{rank}"], stdout=out, stderr=subprocess.STDOUT,
            env=env))
    end, failed = time.time() + wait, None
    while time.time() < end and any(process.poll() is None for process in running):
        if failed is None and any(process.poll() for process in running): failed = time.time()
        if look: look(place, running)
        time.sleep(0.1 if look else 0.02)
    took = time.time() - failed if failed else 0
    codes = [process.poll() for process in running]
    for process in running:
        if process.poll() is None: process.kill(); process.wait()
    said = [open(f"{place}/said{rank}").read() for rank in range(4)]
    wrote = [open(f"{place}/out{rank}", "rb").read() if os.path.exists(f"{place}/out{rank}") else b"" for rank
        in range(4)]
    for rank in range(4):
        path = f"{place}/clock{rank}"
        noted[rank] = [list(map(int, line.split())) for line in open(path)] if os.path.exists(path) else []
    shutil.rmtree(place)
    return said, codes, wrote, took

# For each rank what `mover-engram/src/clock.rs` says of each fetch in the last run.
noted = [[]] * 4
def latest(lines):
    """The fetch at which a rank had its own rows latest after another one had, and why that was."""
    known = [{note[0]: (note, before) for before, note in zip([[0] * 8] + own, own)} for own in noted]
    def spread(number):
        had = [one[number][0][2] or one[number][0][3] for one in known]
        return max(had) - min(had)
    all_have = set.intersection(*map(set, known)) if all(known) else set()
    if not all_have: return "no fetch that all ranks have noted"
    number = max(all_have, key=spread)
    start = min(one[number][0][1] for one in known)
    text = f"line {number}, `{lines[number]}`: {spread(number) / 1e6:.2f} s between the ranks"
    for rank, one in enumerate(known):
        note, before = one[number]
        asked, had, over = ((at - start) / 1e6 if at else float("nan") for at in note[1:4])
        thread = 5 if lines[number].split()[1] == "1" else 6
        own, reads = (note[4] - before[4]) / 1e6, (note[thread] - before[thread]) / 1e6
        since, results = (note[3] - before[3]) / 1e6 if before[3] else 0, (note[7] - before[7]) / 1e6
        text += (f"\n      rank {rank} asked at {asked:.2f} s, had its rows at {had:.2f} and was done at {over:.2f}; "
            f"in the {since:.2f} s since its last fetch it waited {own:.2f} s for a processor, its reader {reads:.2f} "
            f"s, and the test itself took {results:.2f} s for its results")
    return text

def expected(folder, lines):
    with open(f"{folder}/script", "w") as f: f.write("\n".join(lines) + "\n")
    what = "numbers" if kind == "mover" else "expect"
    subprocess.run([f"{programs}/files", what, folder, f"{folder}/script"], check=True)
    return [open(f"{folder}/expect{rank}", "rb").read() for rank in range(4)]

def on_gpu(wrote, rows):
    # The raw bytes and the headers have already been checked against files.cpp. Leave out the headers.
    command = [f"{programs}/gpu", f"{programs}/cpp.cubin", f"{programs}/rust.cubin", str(rows)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as gpu:
        for rank in wrote:
            at = 0
            while at < len(rank):
                _, _, tokens = struct.unpack_from("<3I", rank, at)
                end = at + 12 + tokens * 24 * 264
                gpu.stdin.write(memoryview(rank)[at + 12:end])
                at = end
    if gpu.returncode: raise subprocess.CalledProcessError(gpu.returncode, command)

def first_difference(wrote, should, lines):
    """The first fetch for which a rank has something else, and what."""
    for rank, (mine, theirs) in enumerate(zip(wrote, should)):
        at = 0
        while at < len(theirs):
            head = struct.unpack_from("<3I", theirs, at)
            end = at + 12 + head[2] * 24 * row
            if mine[at:end] != theirs[at:end]:
                got = struct.unpack_from("<3I", mine, at) if at + 12 <= len(mine) else None
                places = range(at + 12, end, row)
                rows = [i for i, place in enumerate(places) if mine[place:place + row] != theirs[place:place + row]]
                return (f"rank {rank} has other rows for `{lines[head[0]]}`: line, first token and count are {got} and "
                    f"not {head}, and {len(rows)} rows differ, the first ones are {rows[:5]}")
            at = end
        if len(mine) > at: return f"rank {rank} has more rows than it should"
    return ""

bad = 0
def failed(what, said, codes, why):
    global bad
    bad += 1
    print(f"{what}: {why}; ends {codes}")
    for text in said: print("    " + "\n    ".join(text.strip().splitlines()[-3:]))

if kind == "gpu" and count < 1: sys.exit("the GPU test needs at least one script")
# Those who compare rows take one kind for each script, and so may need only one.
some_of = {seed % 2 + 1 for seed in range(seed0, seed0 + count)} if kind in ("right", "mover", "gpu") else {1, 2}
folders = {version: make(version) for version in some_of}
disk = {"LD_PRELOAD": f"{programs}/libdisk.so"}
if os.environ.get("REAL_DISK"):
    if kind not in ("right", "gpu"): sys.exit(f"{kind} needs the stand-in for the disk")
    disk = {}
if kind in ("right", "mover", "gpu"):
    rows = 0
    # `libkernel.so` finds the stand-in for CUDA only if that is there from the start.
    kernel = f"{programs}/libcuda.so.1 {programs}/libkernel.so" if kind == "mover" else ""
    if kernel: disk["LD_PRELOAD"] += " " + kernel
    for seed in range(seed0, seed0 + count):
        folder, lines = folders[seed % 2 + 1], script(seed, long=seed % 3 == 0)
        settings = {"RING_DELAY": str([0, 5, 30][seed % 3]), "ENGRAM_MIB": str([16, 0, 1, 200][seed % 4])}
        settings["DISK_SLOW"] = str(seed // 2 % 2)
        should = expected(folder, lines)
        said, codes, wrote, _ = ring(folder, lines, seed, settings)
        if os.environ.get("CLOCKS") or codes != [0] * 4: print(f"script {seed}: the latest fetch is {latest(lines)}")
        if codes != [0] * 4: failed(f"script {seed}", said, codes, "it should end well")
        elif wrote != should: failed(f"script {seed}", said, codes, first_difference(wrote, should, lines))
        else:
            fetched = 24 * sum(int(re.search(r"(\d+) tokens", text)[1]) for text in said)
            if kind == "gpu": on_gpu(wrote, fetched)
            rows += fetched
    print(f"{count - bad} of {count} scripts bring the rows that ds41-fast gives, {rows} in all")
elif kind == "memory":
    # The tables have holes where these tokens have their rows, but a hole is read like all else.
    tokens, each = 180000, 3000
    folder = f"{top}/many"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    for file in os.listdir(folders[1]):
        if file == HASH or file.startswith("engram_L"): os.symlink(f"{folders[1]}/{file}", f"{folder}/{file}")
    r = random.Random(seed0)
    with open(f"{folder}/fours", "wb") as f:
        for _ in range(tokens): f.write(struct.pack("<4I", *(r.randrange(VOCABULARY) for _ in range(4))))
    def holds(process):
        """What a process has written to and still holds, in KiB. The stand-in for the network is not in it."""
        try: return int(re.search(r"RssAnon:\s+(\d+)", open(f"/proc/{process.pid}/status").read())[1])
        except (OSError, TypeError): return 0
    for mib, times in (16, count), (64, count), (1024, 0):
        # A rank has 6 of the 24 rows of a token, on average, and a row takes 284 bytes of the cache of its layer.
        slots = mib * (1 << 20) // 2 // 284
        passes = times * slots // (6 * each) + 1
        lines, starts, seen = ["sleep 3000"], [], [[] for _ in range(4)]
        for number in range(passes):
            start = number * each % tokens
            lines += [f"begin {start} {each} 0 1"]
            lines += [f"fetch {layer} {start + a} {b - a}" for layer in (1, 14) for a, b in blocks(each)]
            lines += ["end"] + decode(random.Random(number))
        def look(place, running):
            for rank, process in enumerate(running):
                clock = f"{place}/clock{rank}"
                seen[rank].append((os.path.getsize(clock) if os.path.exists(clock) else 0, holds(process)))
        said, codes, wrote, _ = ring(folder, lines, seed0, {"ENGRAM_MIB": str(mib)}, wait=1500, look=look)
        whole = max(size for size, _ in seen[0])
        # What each rank says itself, and the most in each half of the passes. The first ones make the buffers.
        start = [[int(kib) // 1024 for kib in re.findall(r"holds (\d+) KiB", text)] for text in said]
        halves = [[max([kib for size, kib in one if (size > whole / 2) == late], default=0) for one in seen]
            for late in (False, True)]
        fine = codes == [0] * 4 and all(b <= a + 1024 for a, b in zip(*halves))
        bad += not fine and codes == [0] * 4
        read = 6 * each * passes / slots
        print(f"{'ok  ' if fine else 'BAD '} caches of {mib} MiB, and {read:.1f} times as many rows in {passes} "
            f"prompts: {start[0]} MiB with the links, the files and the cache, then up to "
            f"{[kib // 1024 for kib in halves[0]]} in the first half and {[kib // 1024 for kib in halves[1]]} in the "
            f"second; ends {codes}", flush=True)
        if codes != [0] * 4: failed("", said, codes, "it should end well")
elif kind == "broken":
    r = random.Random(seed0)
    lines = script(5, long=False)
    middle = next(i for i, line in enumerate(lines) if line.startswith("fetch 14") and i > len(lines) // 2)
    def with_line(line, at=middle): return lines[:at] + [line] + lines[at:]
    def copy(name, change, version=1):
        """A folder with the same files but those that `change` puts there."""
        folder = f"{top}/{name}"
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        for file in os.listdir(folders[version]):
            if file == HASH or file.startswith("engram_L"): os.symlink(f"{folders[version]}/{file}", f"{folder}/{file}")
        os.symlink(f"{folders[version]}/fours", f"{folder}/fours")
        change(folder)
        return folder
    def own(folder, path):
        """A file of its own instead of the link. It has the same holes."""
        subprocess.run(["cp", "--sparse=always", "--remove-destination", os.path.realpath(path), path], check=True)
        return path
    def shorter(layer, rank):
        def change(folder):
            path = own(folder, table(folder, layer, rank))
            os.truncate(path, os.path.getsize(path) - 1)
        return change
    def spoil(name, at):
        def change(folder):
            with open(own(folder, f"{folder}/{name}"), "r+b") as f:
                f.seek(at); byte = f.read(1)[0]
                f.seek(at); f.write(bytes([byte ^ 1]))
        return change
    def constants(at):
        """Other constants for the hash, whose checksum is right."""
        def change(folder):
            path = own(folder, f"{folder}/{HASH}")
            data = bytearray(open(path, "rb").read()[:-32])
            data[at] ^= 1
            with open(path, "wb") as f: f.write(data + hashlib.sha256(data).digest())
        return change
    def twice(layer):
        """Ranks 0 and 1 have the same file."""
        def change(folder):
            with open(own(folder, table(folder, layer, 0)), "r+b") as f:
                f.seek(1536 << 20); f.write(b"rows")
            os.remove(table(folder, layer, 1))
            os.symlink(table(folder, layer, 0), table(folder, layer, 1))
        return change
    # What is done, to which rank, and what has to be in the words of some rank. An answer of the disk that is broken
    # may be asked for again, so that case may also end well.
    cases = [("a rank dies between two layers", dict(lines=with_line("die 2")), None)]
    cases.append(("a rank dies while others wait for it", dict(lines=with_line("die 1", 3)), None))
    cases.append(("a file gets shorter", dict(lines=with_line("cut 3 14 5", 0), folders={3: copy("cut", lambda folder:
        own(folder, table(folder, 14, 3)))}, settings={"ENGRAM_MIB": "0"}), "cut/engram_L14_rank3.bin"))
    cases.append(("the same for layer 1", dict(lines=with_line("cut 0 1 5", 0), folders={0: copy("cut1", lambda folder:
        own(folder, table(folder, 1, 0)))}, settings={"ENGRAM_MIB": "0"}), "cut1/engram_L1_rank0.bin"))
    for layer, rank in (1, 1), (14, 2):
        cases.append((f"a file is too short for layer {layer}", dict(folders={rank: copy(f"short{layer}",
            shorter(layer, rank))}), "its rows need"))
    cases.append(("one rank has files with a header", dict(folders={2: folders[2]}), "another"))
    cases.append(("a header with a wrong bit", dict(version=2, folders={1: copy("header", spoil("engram_L14_rank1.bin",
        60), 2)}), "the header's checksum is wrong"))
    cases.append(("a name of a token with a wrong bit", dict(folders={3: copy("hash", spoil(HASH, 5000))}),
        "the checksum is wrong"))
    cases.append(("a file of another rank", dict(version=2, folders={0: copy("other", lambda folder: (os.remove(table(
        folder, 1, 0)), os.symlink(os.path.realpath(table(folder, 1, 1)), table(folder, 1, 0))), 2)}), "instead of"))
    cases.append(("no file", dict(folders={1: copy("none", lambda folder: os.remove(table(folder, 1, 1)))}),
        "No such file"))
    for what, at in ("tokens", 12), ("factors", 40):
        cases.append((f"the hash has other {what}", dict(folders={2: copy(what, constants(at))}), "model"))
    for layer in 1, 14:
        both = copy(f"twice{layer}", twice(layer))
        cases.append((f"ranks 0 and 1 have the same file for layer {layer}", dict(folders={0: both, 1: both}),
            "is the same file as"))
    cases.append(("no io_uring", dict(each={2: {"DISK_FAIL": "setup:1"}}), "has no io_uring"))
    # The first time the file is opened to look at its header.
    cases.append(("no reads around the cache", dict(each={1: {"DISK_ROOT": table(folders[1], 14, 1), "DISK_FAIL":
        "open:2"}}), "O_DIRECT"))
    cases.append(("too little memory", dict(settings={"ENGRAM_MIB": str(1 << 27)}), "no memory for"))
    for what in "short", "eio", "stranger":
        nth = r.randrange(2, 200)
        cases.append((f"the disk answers with `{what}` at {nth}", dict(settings={"ENGRAM_MIB": "0"}, each={
            r.randrange(4): {"DISK_FAIL": f"{what}:{nth}"}}), "may end well"))
    for seed, (what, case, word) in enumerate(cases, 1000):
        folder, those = folders[case.pop("version", 1)], case.pop("lines", lines)
        should = expected(folder, [line for line in those])
        said, codes, wrote, took = ring(folder, those, seed, **case)
        words = " ".join(said)
        if word == "may end well" and codes == [0] * 4 and wrote == should: print(f"{what}: it is read again"); continue
        if None in codes or 0 in codes: failed(what, said, codes, "all ranks should stop")
        elif any(not whole.startswith(part) for part, whole in zip(wrote, should)): failed(what, said, codes,
            "a rank has other rows")
        elif word and word != "may end well" and word not in words: failed(what, said, codes, f"nobody says `{word}`")
        else: print(f"{what}: all stop within {took:.1f} s. " + next((line for text in said for line in
            text.splitlines() if (word or "stops") in line), "")[:150])
    print(f"{len(cases)} cases, {bad} end in another way than they should")
sys.exit(bool(bad))
