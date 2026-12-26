#!/usr/bin/env python3
"""Runs rings of four processes on the stand-in for libibverbs.

    run.py FOLDER KIND [COUNT] [SEED] [cables]

FOLDER holds `libibverbs.so.1`, `original` and `ring_rank` (the ported one). KIND is `original`, `ported`, or `mixed`:
rings with one to three ranks of each. `same` runs a script with both and compares what each queue pair was asked to do.
`broken` lets calls fail in one rank and looks at how all of them end. `apart` takes both, and looks whether two ranks
ever send something long to the same one at once. In `silent` a kernel of one rank never says that its numbers are
there, and then that rank has to say so, and no other. In `late` one rank stands still, and the others have to say
which one. In `after` it sends when they have given up already, and they still have to name it. In `behind` one rank
reads a slot late, and nobody may have written to it yet.

`lost` needs `cables`. There all writes of one rank get lost from some point on, so that only a part of an exchange
between the CPUs is there, and nobody may say that all has come.

`asleep` needs `cables`. There SparkNet's threads are held between their looks and their sleep (`held.py`), and none may
sleep on although there is something to do. COUNT rings have scripts, orders and delays of their own, from SEED on.

`library` needs `cables` too. There SparkNet's library is missing, or it is another release. Each message has to say
which one is needed.

`like` has a folder in the place of COUNT, where `four.py` left what its four movers asked SparkNet for. ds41-fast does
the same operations then, and has to make the same writes.

With `cables` there is no switch, and each rank has cables to its neighbours only. Then both programs call SparkNet's
library, and `same` compares these calls. FOLDER needs what `build.sh` makes with a third argument."""
import collections, itertools, json, os, pathlib, random, re, signal, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from ring_map import ring_map

cables = "cables" in sys.argv
if cables: sys.argv.remove("cables")
ROWS = 5120
folder, kind = os.path.abspath(sys.argv[1]), sys.argv[2]
left = sys.argv.pop(3) if kind == "like" else None
rounds, seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 4, int(sys.argv[4]) if len(sys.argv) > 4 else 1

def gpu(op, count, width=0, extra=0, flags=1, overlap=0): return f"gpu {op} {count} {width} {extra} {flags} {overlap}"

def random_line(r, small):
    """An operation as the engine asks for it: sizes of its drivers, flags that it sets."""
    most = 200_000 if small else 3_145_728
    pick = r.randrange(14)
    flags = 1 if r.random() < 0.9 else 0
    if pick <= 1: return [gpu(1, r.choice([1, 5, 64, 65, 3000, 6144, ROWS, r.randrange(1, most)]), 4, 0, flags | 4)]
    if pick == 2:
        return [gpu(3, r.choice([16, 17, 31, 16384, 16399, ROWS * r.randrange(4, 193), r.randrange(16, most + 1)]), 4,
        0, flags | 8)]
    if pick == 3: return [gpu(4, r.randrange(1, most // 2), r.choice([1, 2]), 0, flags)]
    if pick == 4: return [gpu(6, r.randrange(1, most // 4), 4, 0, flags)]
    if pick == 5: return [gpu(7, r.randrange(1, most // 2), 2, 0, flags)]
    if pick == 6:
        # The last rows of each rank have a flag of their own, 64. Only a ring of cables looks at it.
        return [gpu(8, r.choice([1, 256, 257, 24575, 24576, 131072, 131073, 524288, 524289, r.randrange(1, most * 4)]),
            1, 0, flags | r.choice([0, 0, 64]))]
    if pick == 7: rows = r.randrange(1, 9); return [gpu(10, ROWS * rows, 4, rows, flags)]
    # From so many rows on, the neighbours pass sums on.
    if pick == 8:
        rows = r.choice([102, 103]) if r.random() < 0.3 else r.randrange(9, 193 if not small else 24)
        return [gpu(11, ROWS * rows, 4, rows, flags | 8)]
    if pick == 9:
        rows = r.choice([51, 52]) if r.random() < 0.3 else r.randrange(9, 193 if not small else 24)
        return [gpu(12, ROWS * rows, 4, rows + r.choice([0, 2560]) * 65536, flags | 8)]
    if pick == 10:
        # Chunks of something long, each asked for once the last but one is read. Only pieces that go in phases may do
        # so.
        op, each = r.choice([(4, r.randrange(524289, 9 << 20)), (6, r.randrange(131073, 3 << 20)),
            (8, r.randrange(524289, 12 << 20))])
        if small: each = {4: 600_000, 6: 140_000, 8: 700_000}[op]
        return [gpu(op, each, 4 if op == 6 else 1, 0, flags, 1 if i else 0) for i in range(r.randrange(2, 5))]
    if pick == 11:
        what, long = r.choice(["gather", "scatter"]), r.randrange(1, 200_000 if small else 3_000_000)
        return [f"{what} {4 * r.choice([1, 100, 2048, 2049, 81920, long])}"]
    if pick == 12:
        sparse = f"sparse {r.choice([1, 40, 800, 20_000 if small else 70_000])}"
        return [r.choice([sparse, f"compact {r.randrange(1, 300)} 4", f"compact {r.randrange(1, 40)} 2"])]
    return [r.choice([f"best {r.randrange(1, 200)}", f"small {r.choice([1, 8, 200, 4096])}"])]

def long_ones(seed):
    """Only operations that go in phases, some of them asked for ahead."""
    r = random.Random(seed)
    sizes = ((4, 524_289, 1), (6, 131_073, 4), (8, 524_289, 1))
    return [gpu(op, r.randrange(least, 2 * least), width, 0, 1, r.randrange(2)) for op, least, width
        in r.choices(sizes, k=10)]

def routes():
    """An operation for each shorter route of a ring of cables: in pairs, passed on in one, two and four waves, around,
    and to those who read the last rows. Then the largest that don't go in pairs, around or passed on yet,
    and one of a kind that never is."""
    return [gpu(6, 140_000, 4, 0, 1), gpu(7, 40_000, 2, 0, 1), gpu(11, ROWS * 103, 4, 103, 9),
        gpu(12, ROWS * 52, 4, 52, 9), gpu(8, 140_000, 1, 0, 1), gpu(8, 50_000, 1, 0, 65),
        gpu(6, 131_072, 4, 0, 1), gpu(8, 131_072, 1, 0, 1), gpu(7, 32_767, 2, 0, 1), gpu(11, ROWS * 102, 4, 102, 9),
        gpu(12, ROWS * 51, 4, 51, 9), gpu(10, ROWS * 13, 4, 13, 1)] if cables else []

def script(seed, small=False, lines=14):
    r, out, message = random.Random(seed), [], 0
    while len(out) < lines:
        if r.random() < 0.15:
            size = r.choice([1, 200, 256, 257, 4000, 4080] if cables else [1, 200, 256, 257, 5000, 300_000])
            out.append(f"message {size} {message}"); message += 1
        out += random_line(r, small)
    # Exchanges that have to be cut into several pieces of 12 MiB.
    if not small: out += [f"sparse {r.randrange(60_000, 70_000)}", f"gather {4 * r.randrange(1_600_000, 3_000_000)}"]
    return out + ["small 8"]

def ring(programs, lines, seed, settings={}, trace=False, wait=240, each={}):
    """One ring. Returns what each rank said, how it ended (a negative number for a signal, `None` if it never did) and
    its trace."""
    place = tempfile.mkdtemp(prefix="ring-", dir=os.environ.get("RING_TMP", "/tmp"))
    with open(f"{place}/script", "w") as f: f.write("\n".join(lines) + "\n")
    if cables:
        with open(f"{place}/map.json", "w") as f: json.dump(ring_map(), f)
        settings = {"SPARKNET_REAL": f"{folder}/sparknet_real.so", **settings, "RING_CABLES": "1",
            "DS41_SPARKNET_MAP": f"{place}/map.json"}
    # Linux gives ports from 32768 on to whoever connects.
    port, running = 12000 + (os.getpid() * 131 + seed * 257) % 20000, []
    for rank, program in enumerate(programs):
        env = {**os.environ, "RING_SEA": f"{place}/sea", "RING_RANK": str(rank), "RING_SEED": str(seed),
            "LD_LIBRARY_PATH": folder, **settings, **each.get(rank, {})}
        if trace: env["SPARKNET_LOG" if cables and trace != "verbs" else "RING_TRACE"] = f"{place}/trace{rank}"
        out = open(f"{place}/out{rank}", "w")
        running.append(subprocess.Popen([f"{folder}/{program}", str(rank), str(port), str(seed), f"{place}/script"],
            stdout=out, stderr=subprocess.STDOUT, env=env))
    # Once one has failed, the others get 30 more seconds to notice.
    end = time.time() + wait
    while time.time() < end and any(process.poll() is None for process in running):
        if any(process.poll() for process in running): end = min(end, time.time() + 30)
        time.sleep(0.02)
    codes = [process.poll() for process in running]
    for process in running:
        if process.poll() is None: process.kill(); process.wait()
    said = [open(f"{place}/out{rank}").read() for rank in range(4)]
    traces = [open(f"{place}/trace{rank}").read().splitlines() if trace and os.path.exists(f"{place}/trace{rank}")
        else [] for rank in range(4)]
    subprocess.run(["rm", "-rf", place])
    return said, codes, traces

def names(kind, seed):
    original = "original_cables" if cables else "original"
    if kind != "mixed": return [{"original": original, "ported": "ring_rank"}[kind]] * 4
    mask = seed % 14 + 1
    return ["ring_rank" if mask >> rank & 1 else original for rank in range(4)]

def by_pair(trace):
    """What was posted on each queue pair, and all other calls. Which completion comes first is chance, so only each
    pair has an order.

    Within an operation the pieces go out as soon as their waves and sums are there, which is chance too. So these are
    sorted, each with the flag behind it. So are the calls that close everything: the stand-in refuses wrong orders."""
    posts, rest = collections.defaultdict(list), []
    for line in trace:
        found = re.match(r"post pair=(\d+) (.*) name=\S+ (.*) to=\S+$", line)
        if found: posts[int(found[1])].append(f"{found[2]} {found[3]}")
        else: rest.append(line)
    for pair, lines in posts.items():
        units = [[]]
        for line in lines:
            units[-1].append(line)
            if "signaled=1" in line: units.append([])
        flag = lambda numbered: numbered[1][-1] if numbered[1] and numbered[1][-1].startswith("op=0") else numbered[0]
        operations = [[unit for _, unit in group] for _, group in itertools.groupby(enumerate(units), flag)]
        posts[pair] = [line for operation in operations for unit in sorted(operation) for line in unit]
    end = next((i for i, line in enumerate(rest) if line.startswith("destroy_qp")), len(rest))
    return posts, rest[:end] + sorted(rest[end:])

def by_object(trace):
    """The calls to SparkNet: the writes for each rank and rail, and all others for each of the library's two parts.
    Each has an order of its own. Within an operation the writes are sorted, as in `by_pair`."""
    writes, rest = collections.defaultdict(list), []
    for line in trace:
        about, what = line.split(" ", 1)
        if "." in about: writes[about].append(what)
        else: rest.append(line)
    for about, lines in writes.items():
        operations = itertools.groupby(lines, lambda line: re.search(r"value=(\w+)", line)[1])
        writes[about] = [line for _, group in operations for line in sorted(group)]
    for part in ("mesh", "host", "wake"): writes[part] = [line for line in rest if line.startswith(part)]
    return writes, []

bad = 0
def failed(seed, programs, said, codes, why):
    global bad
    bad += 1
    print(f"ring {seed} {programs}: {why}; ends {codes}")
    for text in said: print("    " + "\n    ".join(text.strip().splitlines()[-4:]))

def went_around(trace):
    """Whether a rank did without the call that failed: a queue pair with less room in its requests is made instead, or
    there is no pair for messages, and they go over the sockets."""
    rest = trace[next(i for i, line in enumerate(trace) if line.startswith("FAIL")) + 1:]
    setup = rest[:next((i for i, line in enumerate(rest) if line.startswith("post")), len(rest))]
    again = re.match(r"create_qp .*inline=64 ", rest[0])
    return bool(again) or any(line.startswith("destroy_comp_channel") for line in setup)

if kind in ("original", "ported", "mixed"):
    writes = 0
    for seed in range(seed0, seed0 + rounds):
        settings = {"RING_DELAY": str([0, 5, 30, 300][seed % 4])}
        if seed % 2 == 0: settings["RING_SLOW"] = f"{seed // 2 % 8},{[2000, 20000][seed % 3 == 0]}"
        programs = names(kind, seed)
        # With the longest delays a big operation would take longer than the 5 s that both rings give it.
        said, codes, _ = ring(programs, script(seed, small=seed % 4 != 1), seed, settings)
        if codes != [0] * 4 or any("WRONG" in text for text in said):
            failed(seed, programs, said, codes, "it should end well")
        else: writes += sum(int(re.search(r"(\d+) writes", text)[1]) for text in said)
    print(f"{rounds - bad} of {rounds} rings ({kind}) have all results as computed, with {writes} writes between ranks")
elif kind == "apart":
    for seed, which in itertools.product(range(seed0, seed0 + rounds), ("original", "ported")):
        settings = {"RING_DELAY": str([5, 30, 100][seed % 3]), "RING_APART": "1", "RING_SLOW": f"{seed % 8},1000"}
        said, codes, _ = ring(names(which, seed), long_ones(seed), seed, settings)
        if codes != [0] * 4 or any("WRONG" in text for text in said): failed(seed, which, said, codes, "they meet")
    print(f"{rounds} rings of each kind, {bad} in which two ranks sent to the same one at once")
elif kind == "same":
    lines = 0
    for seed in range(seed0, seed0 + rounds):
        runs = [ring(names(which, seed), routes() + script(seed, small=True), seed, {"RING_DELAY": "5"}, trace=True)
            for which in ("original", "ported")]
        for said, codes, _ in runs:
            if codes != [0] * 4: failed(seed, [], said, codes, "it should end well")
        for rank in range(4):
            (one, rest), (two, other) = (by_object if cables else by_pair)(runs[0][2][rank]), (by_object if cables
                else by_pair)(runs[1][2][rank])
            # The port lets the CPUs of all ranks meet once more before one goes away.
            if cables:
                last = [i for i, line in enumerate(two["host"]) if "patience=1000000 " in line and " op " in line]
                if last != [len(two["host"]) - 2]: failed(seed, [], two["host"][-3:], [], f"rank {rank} parts oddly")
                for i in last: del two["host"][i]
            lines += sum(map(len, one.values())) + len(rest)
            for pair in sorted(set(one) | set(two)):
                if one[pair] != two[pair]:
                    at = next((i for i, (a, b) in enumerate(zip(one[pair], two[pair])) if a != b),
                        min(len(one[pair]), len(two[pair])))
                    failed(seed, [], [str(one[pair][at:at + 2]), str(two[pair][at:at + 2])], [],
                        f"rank {rank} pair {pair} differs at post {at} of {len(one[pair])} and {len(two[pair])}")
            if rest != other:
                at = next((i for i, (a, b) in enumerate(zip(rest, other)) if a != b), min(len(rest), len(other)))
                failed(seed, [], [str(rest[at:at + 3]), str(other[at:at + 3])], [],
                    f"rank {rank} makes other calls from {at} of {len(rest)} and {len(other)} on")
    print(f"{rounds} scripts, {lines} calls of the original compared, {bad} differences")
elif kind == "like":
    movers = [open(f"{left}/calls{rank}").read().splitlines() for rank in range(4)]
    asked = [[line.split(": ")[1] for line in trace if line.startswith("asked")] for trace in movers]
    if not asked[0] or any(one != asked[0] for one in asked): sys.exit("the movers asked for different operations")
    # A long prompt asks for gigabytes. A ring that runs out of time says nothing about what it didn't get to.
    wait = 240 + 5 * len(asked[0])
    lines = [f"gpu {line} 0" for line in asked[0]]
    said, codes, traces = ring(["original_cables"] * 4, lines, 1, trace=True, wait=wait)
    if None in codes: sys.exit(f"ds41-fast's ring hasn't ended within {wait} s, so nothing was compared: {codes}")
    if codes != [0] * 4: failed(1, [], said, codes, "it should end well")
    count = 0
    for rank in range(4):
        one, two = ({about: lines for about, lines in by_object(trace)[0].items() if "." in about} for trace
            in (traces[rank], movers[rank]))
        count += sum(map(len, one.values()))
        for way in sorted(set(one) | set(two)):
            both = one.get(way, []), two.get(way, [])
            if both[0] == both[1]: continue
            at = next((i for i, (a, b) in enumerate(zip(*both)) if a != b), min(map(len, both)))
            failed(1, [], [str(each[at:at + 2]) for each in both], [],
                f"rank {rank} differs on way {way} at write {at} of {len(both[0])} and {len(both[1])}")
    kinds = collections.Counter(line.split()[0] for line in asked[0])
    print(f"{len(asked[0])} operations (of each kind: {dict(kinds)}), {count} writes of ds41-fast compared, "
        f"{bad} differences")
elif kind == "broken":
    # Each call that can fail, at some of the times it is made, in one rank of a ring that is otherwise well.
    calls = {"get_device_list": 8, "open_device": 8, "query_port": 8, "query_gid_ex": 20, "alloc_pd": 8,
        "create_cq": 14, "reg_mr": 12, "create_qp": 18, "modify_qp": 54, "post_send": 300, "poll_cq": 3000, "wc": 100,
        "cut": 100, "mute": 100, "pull": 100, "mesh_create": 1, "mesh_connect": 1, "mesh_start": 1, "host_create": 1,
        "host_blob": 1, "host_connect": 1, "host_start": 1, "write": 40, "written": 300, "host_op": 8, "send": 2,
        "sent": 2} if cables \
        else {"get_device_list": 6, "open_device": 6, "alloc_pd": 6, "create_cq": 13, "reg_mr": 24, "create_qp": 15,
        "query_gid": 6, "modify_qp": 45,
             "post_recv": 385, "post_send": 60, "poll_cq": 3000, "wc": 40, "cut": 30, "mute": 30, "note": 8}
    # These fail in SparkNet's library, or seem to.
    library = {"mesh_create", "mesh_connect", "mesh_start", "host_create", "host_blob", "host_connect", "host_start",
        "write", "written", "host_op", "send", "sent"}
    program, ends = os.environ.get("RING_BROKEN", "ported"), collections.Counter()
    came = stopped = around = 0
    for seed in range(seed0, seed0 + rounds):
        r = random.Random(seed)
        call = list(calls)[seed % len(calls)]
        nth = 1 if seed < len(calls) else r.randrange(1, calls[call] + 1)
        start = time.time()
        where = 0 if call in ("send", "sent") else 1  # Only rank 0 sends messages.
        fail = {("SPARKNET" if call in library else "RING") + "_FAIL": f"{call}:{nth}"}
        said, codes, traces = ring(names(program, seed), script(seed, small=True, lines=10), seed, {"RING_DELAY": "5"},
            trace=True if call in library else "verbs", wait=90, each={where: fail})
        hit = any(line.startswith(("FAIL", "cut")) for line in traces[where]) or call == "mute"
        # A rank may end well (0) or say that it stops (3). It never says that a result is right when it isn't (5),
        # waits for ever or dies of a signal.
        for code in codes: ends[code] += 1
        came += hit
        stopped += hit and codes == [3, 3, 3, 3]
        left = [line for trace, code in zip(traces, codes) if code in (0, 3) for line in trace
            if line.startswith("left") and re.search(r"=[1-9]", line)]
        if any(code not in (0, 3) for code in codes) or any("WRONG" in text for text in said):
            failed(seed, [f"{call}:{nth}"], said, codes, "bad end")
        elif program == "ported" and left: failed(seed, [f"{call}:{nth}"], said, codes, f"something is left: {left}")
        elif program == "ported" and hit and not cables and call in ("post_send", "poll_cq", "wc") \
                and "nothing came" in said[1]:
            failed(seed, [f"{call}:{nth}"], said, codes, "the kernels of that rank weren't told")
        elif program == "ported" and hit and not cables and call == "wc" \
                and not re.search(r"a (write|message).*(fail|n't)", said[1]):
            failed(seed, [f"{call}:{nth}"], said, codes, "the ring didn't look at how a write ended")
        # ds41-fast tries some calls again. The port goes on in two cases only.
        elif hit and codes[where] == 0 and (cables or not went_around(traces[1]) if program == "ported"
                else call not in ("create_qp", "post_recv", "modify_qp", "create_cq", "reg_mr")):
            failed(seed, [f"{call}:{nth}"], said, codes, "the failure went unseen")
        around += hit and codes == [0, 0, 0, 0]
        if os.environ.get("RING_SAY"):
            print(f"{call}:{nth} hit={hit} {codes} {time.time() - start:.1f} s",
            [text.strip().splitlines()[-1:] for text in said])
    print(f"{rounds} rings, a failure came in {came}: all ranks stopped in {stopped}, and all ended well in {around}. "
        f"{bad} bad. Ends: {dict(ends)}")
elif kind == "silent":
    for seed in range(seed0, seed0 + rounds):
        rank, own = seed % 4, "this rank's own GPU didn't put its numbers in place in time"
        # With cables a kernel also has to add up what a partner sent, if a band goes in pairs.
        work = [*(gpu(op, 16 * ROWS, 4, 16) for op in (10, 11, 12)), *[gpu(6, 40 * ROWS, 4)] * cables]
        lines = [gpu(8, 5000, 1), f"silent {rank}", work[seed % len(work)]]
        said, codes, _ = ring(["ring_rank"] * 4, lines, seed)
        if codes != [3] * 4 or [own in text for text in said] != [other == rank for other in range(4)]:
            failed(seed, lines, said, codes, f"only rank {rank} should say that it is its own GPU")
    print(f"{rounds} rings with a silent GPU, {bad} bad")
elif kind == "late":
    # Which rank stands still, how, and what the others say. The rank's neighbours hear from it over their cables, and
    # the opposite rank both ways. Whoever has only waited for one of those may say something else, but later.
    own = "this rank's own thread sparknet-proxy stands still"
    ways = ["nap host", "nap gpu"] + (["proxy", "mesh"] if cables else [])
    def standing(seed):
        way, rank, long = ways[seed % len(ways)], seed // len(ways) % 4, seed // len(ways) // 4 % 2
        work = [f"small {[8, 40_000][long]}"] if way in ("nap host", "proxy") else \
            [[gpu(3, 20_000, 4)], [gpu(4 if way == "mesh" else 8, 600_000, 1)]][long]
        lines = ["small 8", *work, *([f"nap {rank} 25000"] if "nap" in way else []), *work * 12]
        each = {rank: {"SPARKNET_REAL": f"{folder}/sparknet_held.so", "SPARKNET_STUCK": f"{way}:4"}}
        return way, rank, long, lines, *ring(["ring_rank"] * 4, lines, seed, each={} if "nap" in way else each)
    seeds = range(seed0, seed0 + rounds)
    # They wait most of the time.
    with ThreadPoolExecutor(4) as pool:
        for seed, (way, rank, long, lines, said, codes, _) in zip(seeds, pool.map(standing, seeds)):
            near, far = [(rank + 1) % 4, (rank + 3) % 4], (rank + 2) % 4
            end = [text.strip().splitlines()[-1] if text.strip() else "" for text in said]
            # Whoever waits for something that isn't passed on says so before the others blame that one.
            if way == "mesh": right = any(f"rank {rank} didn't pass on what rank {near[1 - i]} sent" in said[near[i]]
                for i in range(2))
            elif cables:
                silent = [f"nothing came from rank {one} over the cable to rank {one} (" for one in range(4)]
                right = all(silent[rank] in end[one] for one in near)
                # The long operation 8 goes around the ring. There the opposite rank has only the two between to wait
                # for, and these name the right one.
                around = [silent[one] for one in near] if way == "nap gpu" and long else \
                    [f"nothing came from rank {rank}, neither way around"]
                right = right and all(text in end[far] for text in around)
            # Through a switch some exchanges go in turns, so one rank may wait for one that waits for this one.
            else: right = sum(f"nothing came from rank {rank}," in end[one] or f"exchange with rank {rank} " in end[one]
                for one in [*near, far]) >= 2
            if codes != [3] * 4 or not right or (own in end[rank]) != (way == "proxy"):
                failed(seed, [way, rank, *lines[:3]], said, codes, f"rank {rank} stands still, and nobody says it")
            if os.environ.get("RING_SAY"): print(f"{way} rank {rank} {codes}", *said, sep="\n    ", flush=True)
    print(f"{rounds} rings in which a rank stood still, {bad} bad")
elif kind == "after":
    # The others give up after 5 s and look only after 9. By then all flags are up, so they have to note at once who was
    # missing. What the ring's thread says before that doesn't count.
    def tardy(seed):
        late = seed % 4
        lines = ["small 8", f"nap {late} 6500", gpu(3, 20_000, 4), "nap 4 9000 1"]
        return late, *ring(["ring_rank"] * 4, lines, seed)
    seeds = range(seed0, seed0 + rounds)
    with ThreadPoolExecutor(4) as pool:
        for seed, (late, said, codes, _) in zip(seeds, pool.map(tardy, seeds)):
            end = [text.strip().splitlines()[-1] if text.strip() else "" for text in said]
            if codes != [3] * 4 or not all(f"came from rank {late}" in end[one] for one in range(4) if one != late):
                failed(seed, [], said, codes, f"rank {late} sends too late, and not all others name it")
            if os.environ.get("RING_SAY"): print(f"rank {late} {codes}", *said, sep="\n    ", flush=True)
    print(f"{rounds} rings in which a rank sent too late, {bad} bad")
elif kind == "behind":
    # Operation s + 3 gets the slot of s, and here it is a long one. A rank that still reads s hasn't begun it, so
    # nobody may write to that rank yet. Two small ones lie between, for which no rank waits before it sends.
    for seed in range(seed0, seed0 + rounds):
        r, slow, lines = random.Random(seed), seed % 4, ["small 8"]
        for _ in range(4):
            op, least, width = r.choice([(4, 524_289, 1), (6, 131_073, 4), (8, 524_289, 1)])
            lines += [gpu(4, r.randrange(524_289, 700_000), 1), gpu(1, r.randrange(1, 5000), 4, overlap=1),
                gpu(1, r.randrange(1, 5000), 4, overlap=2), f"nap {slow} 400 3",
                gpu(op, r.randrange(least, 2 * least), width, overlap=2)]
        said, codes, _ = ring(["ring_rank"] * 4, lines, seed, {"RING_DELAY": "5"})
        if codes != [0] * 4: failed(seed, [], said, codes, f"rank {slow} reads late, and somebody has written there")
    print(f"{rounds} rings in which a rank read late, {bad} bad")
elif kind == "lost":
    def loses(seed):
        rank, nth = seed % 4, random.Random(seed).randrange(9, 80)
        fail = {rank: {"RING_FAIL": f"mute:{nth}"}}
        return rank, nth, *ring(["ring_rank"] * 4, ["small 40000"] * 16, seed, each=fail)
    seeds = range(seed0, seed0 + rounds)
    with ThreadPoolExecutor(4) as pool:
        for seed, (rank, nth, said, codes, _) in zip(seeds, pool.map(loses, seeds)):
            others = [said[one] for one in range(4) if one != rank]
            blames = f"came from rank {rank}", f"what rank {rank} sent", f"rank {rank} didn't pass on"
            named = any(blame in text for blame in blames for text in others)
            if codes != [3] * 4 or not named or any("came just after that" in text for text in others):
                failed(seed, [f"mute:{nth}"], said, codes, f"writes of rank {rank} got lost, and it isn't named")
            if os.environ.get("RING_SAY"): print(f"rank {rank} mute:{nth} {codes}", *said, sep="\n    ", flush=True)
    print(f"{rounds} rings in which writes got lost, {bad} bad")
elif kind == "asleep":
    # Each place by itself, one of each side, and all of them. Then the thread looks too early, which has to be seen.
    places = [str(place) for place in range(1, 10)] + ["1,7", "3,6", "3,7", "5,8", "5,9", "2,3,4,5,6,7,8,9"]
    # The second exchange of each pair meets a thread that goes to sleep after the first one.
    lines, counts, early = ["small 8", "small 8", "nap 4 120"] * 150, collections.Counter(), 0
    def sleepers(what):
        seed, hold = what
        settings = {"SPARKNET_REAL": f"{folder}/sparknet_held.so", "SPARKNET_ROCE_IDLE_SPIN_MS": "0",
            "SPARKNET_HOLD_US": "1000", "RING_DELAY": "0", "SPARKNET_HOLD": "1,2,3" if hold == "early" else hold}
        if hold == "early": settings["SPARKNET_EARLY"] = "1"
        return seed, hold, *ring(["ring_rank"] * 4, lines, seed, settings)
    turns = [(seed * 100 + i, hold) for seed in range(seed0, seed0 + rounds)
        for i, hold in enumerate(places + ["early"])]
    with ThreadPoolExecutor(4) as pool:
        for seed, hold, said, codes, _ in pool.map(sleepers, turns):
            found = [re.search(r"slept (\d+), refused (\d+), seen before (\d+), lost (\d+)", text) for text in said]
            numbers = [[int(number) for number in one.groups()] if one else [0] * 4 for one in found]
            total = [sum(column) for column in zip(*numbers)]
            if os.environ.get("RING_SAY"):
                print(f"held at {hold}: slept, refused, seen, lost {total} {codes}", flush=True)
            if hold == "early": early += total[3]; continue
            if codes != [0] * 4 or not all(found) or total[3]: failed(seed, [hold], said, codes, "a thread slept on")
            counts.update(dict(zip(("slept", "refused by the kernel", "seen before", "lost"), total)))
    if not early: failed(seed0, [], [], [], "the test doesn't notice a thread that looks too early")
    print(f"{rounds * len(places)} rings: {dict(counts)}. With a thread that looks too early: {early} lost. {bad} bad")
elif kind == "library":
    source = pathlib.Path(__file__).resolve().parents[3] / "mover-ring/src/sparknet.rs"
    if not source.exists(): source = pathlib.Path("/src/mover-ring/src/sparknet.rs")
    functions = re.findall(r'= c"(\w+)": fn', source.read_text())
    # All functions return 0, but for the one that says the version.
    def says(version):
        return "".join(f"int {name}(void) {{ return {version if 'version_number' in name else 0}; }}\n"
            for name in functions)
    needed = "v0.8.0 of dgx-spark-networking"
    cases = {"none": (None, "cannot open shared object file"),
        "one without a version": (says(0).replace("sparknet_version_number", "other"), 'no "sparknet_version_number"'),
        "0.7.0": (says(700), "are (700, 0, 0, 0, 0) instead of (800, "),
        "0.9.0": (says(900), "are (900, 0, 0, 0, 0) instead of (800, "),
        "0.8.0 with other sizes": (says(800), "are (800, 0, 0, 0, 0) instead of (800, ")}
    for what, (code, why) in cases.items():
        # Not in RING_TMP, which may be memory that no program can run from.
        with tempfile.TemporaryDirectory() as place:
            os.symlink(f"{folder}/libibverbs.so.1", f"{place}/libibverbs.so.1")
            if code: subprocess.run(["gcc", "-shared", "-fPIC", "-x", "c", "-", "-o", f"{place}/libsparknet_roce.so"],
                input=code, text=True, check=True)
            said, codes, _ = ring(["ring_rank"] * 4, ["small 8"], seed0, {"LD_LIBRARY_PATH": place})
        if not all(codes) or not all(why in text and needed in text for text in said):
            failed(seed0, [what], said, codes, "nobody says which library it has to be")
        print(f"{what}: {said[0].strip().splitlines()[-1]}")
    print(f"{len(cases)} wrong libraries, {bad} bad")
else: sys.exit(__doc__)
sys.exit(bad != 0)
