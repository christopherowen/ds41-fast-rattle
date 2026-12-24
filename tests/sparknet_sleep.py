#!/usr/bin/env python3
"""Says whether the compiler kept the order in which SparkNet's thread goes to sleep and is woken.

    python3 tests/sparknet_sleep.py ~/ds41-run/libsparknet_roce.so

It reads the instructions of a finished library of SparkNet 0.8.0 for ARM64, and runs nothing of it.
`mover-ring/README.md`, "Can SparkNet's threads miss a wake?", has the steps S1 to W5 and why their order is enough. The
source of a version is always the same, so only the compiler can make a difference. This goes back from each system call
that sleeps or wakes, on all ways that lead there, and compares what orders the memory on them with what the source
asks for. It ends with 0 if the order is right, and with 1 if it isn't or if this can't tell. OBJDUMP names another
`objdump`, such as one for another computer.
"""
import os, re, subprocess, sys

# What a step does: a4 and a8 are loads that stay behind each older `l` and `m` (`ldar`), and q4 and q8 are weaker ones
# (`ldapr`). l4 is a store that stays behind all that is older (`stlr`). m4 and m8 change a word and are both, and a `w`
# is a change that is less than that. The number has the bytes. Nothing else is seen. So if a step has become a plain
# load or store, it is missing. A `dmb` isn't seen either, but it can only make the order stronger.
SLEEPS = r"[lm]4 m4 a8 a4 (a4 )?[aq]4 [aq]4 "    # S1, S2, S3, whether a GPU or a person works, S4, whether to stop
WAKES = r"l4 m8 a4 [aq]4 m4 "                    # W1, W2, W3, how many threads there may be, W4
STOPS = r"m4 l4 "                                # "stop", and takes "I sleep" back
MOST = 12

def no(why): sys.exit(f"NO: {why}")

file = sys.argv[1]
dump = subprocess.run([os.environ.get("OBJDUMP", "objdump"), "-d", "--no-show-raw-insn", file], text=True,
    stdout=subprocess.PIPE, check=True).stdout
if "aarch64" not in dump[:300]: no(f"{file} isn't for ARM64, or this objdump can't read it")
code, starts, inside = {}, {}, None    # `starts` has the name at each beginning of a function
for line in dump.splitlines():
    if found := re.match(r"([0-9a-f]+) <(.+)>:$", line):
        # The compiler may put a part of a function elsewhere, and calls it `NAME.part.0` or so.
        inside = re.split(r"[.@]", found[2])[0]
        starts[int(found[1], 16)] = found[2]
    elif found := re.match(r" *([0-9a-f]+):\t(\S+)\s*(.*)", line): code[int(found[1], 16)] = found[2], found[3], inside

def body(name):
    return [at for at in code if code[at][2] == name] or no(f"{file} has no function {name}. Has somebody taken its "
        "names out (strip)?")

def target(at):
    """Where a jump or a call goes, and the name if that is where a function begins."""
    found = re.search(r"\b([0-9a-f]+) <([^>+]+)(\+0x[0-9a-f]+)?>", code[at][1])
    if not found: return None, None
    name = found[2].removesuffix("@plt")
    # A call to a function that others can call too goes through a table.
    there = next((start for start in starts if starts[start] == name), None) if name != found[2] else None
    return there or int(found[1], 16), None if found[3] else re.split(r"[.@]", name)[0]

def helper(name):
    """GCC calls these functions, which look for themselves what the CPU can do. Both ways have to be right."""
    kind, size, order = re.fullmatch(r"__aarch64_([a-z]+)(\d+)_(\w+)", name).groups()
    has = {code[at][0] for at in body(name)}
    return ("m" if order == "acq_rel" and {kind + "al", "ldaxr", "stlxr"} <= has else "w") + size

def step(at):
    """What the instruction does to the order, and how it is written."""
    op, args, _ = code[at]
    size = "8" if args.startswith("x") else "4"
    if op in ("ldar", "ldapr", "ldapur"): return ("a" if op == "ldar" else "q") + size, op
    if op in ("stlr", "stlur"): return "l" + size, op
    if op in ("stxr", "stlxr"):
        # The second register is what it stores. The load of the same loop is just before it.
        size = "8" if args.split(", ")[1].startswith("x") else "4"
        loads = [code[at - 4 * back][0] for back in range(1, 9) if at - 4 * back in code]
        load = next((load for load in loads if load in ("ldxr", "ldaxr")), None)
        return ("m" if (load, op) == ("ldaxr", "stlxr") else "w") + size, f"{load}+{op}"
    if found := re.fullmatch(r"(ldadd|swp|cas|ldclr|ldset|ldeor)(a?l?)", op):
        return ("m" if found[2] == "al" else "w") + size, op
    if re.fullmatch(r"st(add|clr|set|eor)l?", op): return "w" + size, op
    if op in ("bl", "b") and (name := target(at)[1]) and name.startswith("__aarch64_"): return helper(name), name
    return None

def after(at):
    """Where it goes on in the same function."""
    op = code[at][0]
    if op in ("ret", "br", "udf", "brk") or op == "bl" and target(at)[1] == "__stack_chk_fail": return []
    if op == "b": return [target(at)[0]]
    # A loop around `stlxr` only tries again.
    again = code.get(at - 4, ("",))[0] in ("stxr", "stlxr")
    return [at + 4, target(at)[0]] if re.match(r"b\.|cbn?z|tbn?z", op) and not again else [at + 4]

before = {}
for at in code:
    for to in after(at):
        # A jump to another function is a call.
        if to in code and code[to][2] == code[at][2]: before.setdefault(to, []).append(at)

def ways(root, enough):
    """The steps on all ways in `root` to a system call, back to where there are `enough`. The small functions around
    the system call count as a part of `root` if the compiler has left them alone, or a part of them."""
    where = body(root)
    called = [at for at in where if code[at][0] in ("b", "bl")]
    for name in ("roce_wake_all", "wake_parked_slot", "futex_wait_private", "futex_wake_private"):
        if any(target(at)[1] == name for at in called):
            where += body(name)
            called = [at for at in where if code[at][0] in ("b", "bl")]
    called = [(at, *target(at)) for at in called]
    found, seen, open_ = set(), set(), [(at, (), None) for at, _, name in called if name == "syscall"]
    while open_:
        state = at, steps, had = open_.pop()
        if state in seen: continue
        seen.add(state)
        # The search for sleeping threads goes around once for each of them, so a step may follow itself.
        if (what := step(at)) and had != at: steps, had = (what,) + steps, at
        if enough(steps): found.add(steps); continue
        if len(steps) > MOST: no(f"{root}: there is a way to {at:x} that this can't follow")
        older = before.get(at, [])
        if at in starts and code[at][2] != root: older = older + [call for call, there, _ in called if there == at]
        if older: open_ += [(to, steps, had) for to in older]
        # `root` has a copy of a small function's first part, and calls only the rest. The whole one is for others.
        elif at in starts and code[at][2] != root: continue
        else: found.add(steps)
    return found

def show(steps): return ", ".join(what[1] for what in steps) or "nothing"
def check(what, some, wanted):
    for steps in sorted(some):
        if not re.fullmatch(wanted, "".join(kind + " " for kind, _ in steps)):
            no(f"{what}: {show(steps)}. That isn't the order of the source")
    if not some: no(f"{what}: it never does")
    forms.extend((what, steps) for steps in sorted(some))

def changes(steps, size): return any(kind in ("m" + size, "w" + size) for kind, _ in steps)
forms = []
check("goes to sleep", ways("proxy_main", lambda steps: changes(steps[1:], "4")), SLEEPS)
check("has work and wakes it", ways("roce_host_op", lambda steps: changes(steps[1:], "8")), WAKES)
check("stops it", ways("roce_stop", lambda steps: changes(steps, "4")), STOPS)

names = re.findall(rb"GCC: \([^)]*\) [\d.]+|clang version [\d.]+", open(file, "rb").read())
made = sorted({name.decode() for name in names})
print("made by", " and ".join(made) or "an unknown compiler")
for what, steps in forms: print(f"{what}: {show(steps)}")
known = all(form in ("stlr", "ldar") or form.startswith("__aarch64_") for _, steps in forms for _, form in steps)
print("YES:", "these are the instructions that mover-ring/README.md talks about" if known
    else "other instructions than those in mover-ring/README.md, but they keep the same order")
