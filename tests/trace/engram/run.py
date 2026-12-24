#!/usr/bin/env python3
"""Lets four processes fetch rows of the Engram from made-up tables, and compares them with what ds41-fast would give.

    run.py PROGRAMS FOLDER KIND [COUNT] [SEED]

PROGRAMS holds `libibverbs.so.1` (tests/trace/verbs), `libdisk.so` (tests/trace/disk), `files` (files.cpp) and
`engram_rank` of `mover-engram`. FOLDER gets the tables, which take 300 MB for each of the two kinds. `right` runs
COUNT scripts that should end well: with other tables, sizes of the cache and delays, and the disk by way of `pread` or
of the stand-in for `io_uring`. `broken` lets something go wrong in one rank, and looks at how all of them end.
`mover` is like `right` with `engram_disk` of `mover`, which has the memory of the GPU too. `libcuda.so.1` stands in for
CUDA, and `libkernel.so` does what the kernel would do.
`gpu` is `right` followed by the two kernels on one GPU. Only the ranks get the stand-ins, not `gpu`."""
import os, random, re, shutil, struct, subprocess, sys, time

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

def prompt(r, rows):
    at, shared = some(r, rows), rows >= 640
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
    for _ in range(12): out += decode(r) if r.random() < 0.6 else prompt(r, r.choice([1, 5, 192, 193, 639, 640, 641,
        1023, 2048, 2049, r.randrange(1, 3000)]))
    if long: out += prompt(r, r.choice([7168, 7169, 8001]))
    return out + decode(r)

def ring(folder, lines, seed, settings={}, each={}, folders={}, wait=300):
    """Four ranks. Returns what each said, how it ended (`None` if it never did), what it wrote, and how long the last
    one took to end after the first one had failed."""
    place = f"{top}/run{seed}"
    shutil.rmtree(place, ignore_errors=True)
    os.makedirs(place)
    with open(f"{place}/script", "w") as f: f.write("\n".join(lines) + "\n")
    port, running = 12000 + (os.getpid() * 131 + seed * 257) % 20000, []
    for rank in range(4):
        env = dict(os.environ, RING_SEA=f"{place}/sea", RING_RANK=str(rank), RING_SEED=str(seed),
            LD_LIBRARY_PATH=programs, DISK_ROOT=f"{top}/", DISK_SEED=str(seed + rank), **settings)
        env |= each.get(rank, {})
        out = open(f"{place}/said{rank}", "w")
        running.append(subprocess.Popen([f"{programs}/{program}", str(rank), str(port), folders.get(rank, folder),
            f"{place}/script", f"{place}/out{rank}"], stdout=out, stderr=subprocess.STDOUT, env=env))
    end, failed = time.time() + wait, None
    while time.time() < end and any(process.poll() is None for process in running):
        if failed is None and any(process.poll() for process in running): failed = time.time()
        time.sleep(0.02)
    took = time.time() - failed if failed else 0
    codes = [process.poll() for process in running]
    for process in running:
        if process.poll() is None: process.kill(); process.wait()
    said = [open(f"{place}/said{rank}").read() for rank in range(4)]
    wrote = [open(f"{place}/out{rank}", "rb").read() if os.path.exists(f"{place}/out{rank}") else b"" for rank
        in range(4)]
    shutil.rmtree(place)
    return said, codes, wrote, took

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
folders = {version: make(version) for version in (1, 2)}
disk = {"LD_PRELOAD": f"{programs}/libdisk.so"}
if kind in ("right", "mover", "gpu"):
    rows = 0
    # `libkernel.so` finds the stand-in for CUDA only if that is there from the start.
    kernel = f"{programs}/libcuda.so.1 {programs}/libkernel.so" if kind == "mover" else ""
    if kernel: disk["LD_PRELOAD"] += " " + kernel
    for seed in range(seed0, seed0 + count):
        folder, lines = folders[seed % 2 + 1], script(seed, long=seed % 3 == 0)
        settings = {"RING_DELAY": str([0, 5, 30][seed % 3]), "ENGRAM_MIB": str([16, 0, 1, 200][seed % 4])}
        if kernel: settings["LD_PRELOAD"] = kernel
        if seed // 2 % 2: settings |= disk | {"DISK_SLOW": str(seed % 2)}
        should = expected(folder, lines)
        said, codes, wrote, _ = ring(folder, lines, seed, settings)
        if codes != [0] * 4: failed(f"script {seed}", said, codes, "it should end well")
        elif wrote != should: failed(f"script {seed}", said, codes, first_difference(wrote, should, lines))
        else:
            fetched = 24 * sum(int(re.search(r"(\d+) tokens", text)[1]) for text in said)
            if kind == "gpu": on_gpu(wrote, fetched)
            rows += fetched
    print(f"{count - bad} of {count} scripts bring the rows that ds41-fast gives, {rows} in all")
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
    # What is done, to which rank, and what has to be in the words of some rank. An answer of the disk that is broken
    # may be asked for again, so that case may also end well.
    cases = [("a rank dies between two layers", dict(lines=with_line("die 2")), None)]
    cases.append(("a rank dies while others wait for it", dict(lines=with_line("die 1", 3)), None))
    cases.append(("a file gets shorter", dict(lines=with_line("cut 3 14 5", 0), folders={3: copy("cut", lambda folder:
        own(folder, table(folder, 14, 3)))}, settings={"ENGRAM_MIB": "0"}), "rank 3 stops"))
    cases.append(("the same for layer 1", dict(lines=with_line("cut 0 1 5", 0), folders={0: copy("cut1", lambda folder:
        own(folder, table(folder, 1, 0)))}, settings={"ENGRAM_MIB": "0"}), "rank 0 stops"))
    for layer, rank in (1, 1), (14, 2):
        cases.append((f"a file is too short for layer {layer}", dict(folders={rank: copy(f"short{layer}",
            shorter(layer, rank))}), "its rows need"))
    cases.append(("one rank has files with a header", dict(folders={2: folders[2]}), "has another"))
    cases.append(("a header with a wrong bit", dict(version=2, folders={1: copy("header", spoil("engram_L14_rank1.bin",
        60), 2)}), "the header's checksum is wrong"))
    cases.append(("a name of a token with a wrong bit", dict(folders={3: copy("hash", spoil(HASH, 5000))}),
        "the checksum is wrong"))
    cases.append(("a file of another rank", dict(version=2, folders={0: copy("other", lambda folder: (os.remove(table(
        folder, 1, 0)), os.symlink(os.path.realpath(table(folder, 1, 1)), table(folder, 1, 0))), 2)}), "instead of"))
    cases.append(("no file", dict(folders={1: copy("none", lambda folder: os.remove(table(folder, 1, 1)))}),
        "No such file"))
    for what in "short", "eio", "stranger":
        nth = r.randrange(2, 200)
        cases.append((f"the disk answers with `{what}` at {nth}", dict(settings=disk | {"ENGRAM_MIB": "0"}, each={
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
