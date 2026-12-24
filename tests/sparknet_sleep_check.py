#!/usr/bin/env python3
"""Checks `sparknet_sleep.py`: it has to say yes to right libraries, whatever their compiler made of them, and no to
spoilt ones.

    python3 tests/sparknet_sleep_check.py SPARKNET PREFIX

SPARKNET is the source of SparkNet 0.8.0, and PREFIX what the names of the ARM64 tools begin with, such as
`aarch64-linux-gnu-`. On a Spark it is empty.
"""
import os, pathlib, subprocess, sys, tempfile

here, sparknet, prefix = pathlib.Path(__file__).parent, pathlib.Path(sys.argv[1]), (sys.argv + [""])[2]
folder = pathlib.Path(tempfile.mkdtemp(prefix="sleep-"))
source = (sparknet / "sparknet/oneshot/_roce_proxy.c").read_text()
# The changes stay in front of the thread of `roce_p2p`, which has the same lines and isn't used here.
source, other, rest = source.partition("static void *p2p_proxy_main(")

S1 = "                            atomic_store_explicit(parked, 1u, memory_order_seq_cst);\n"
S2 = "                            atomic_fetch_add_explicit(&g_parked_count, 1, memory_order_seq_cst);\n"
S3 = "                            uint64_t recheck = atomic_load_explicit(&g_wake_epoch, memory_order_seq_cst);\n"
S4 = "                                __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE) != c->last_seq ||\n"
STOP = "                                !atomic_load_explicit(&c->running, memory_order_acquire)) {\n"
W1 = "    __atomic_store_n(&ctrl[0], seq, __ATOMIC_RELEASE);\n    roce_wake_all();\n"
W2 = "    atomic_fetch_add_explicit(&g_wake_epoch, 1u, memory_order_seq_cst);\n    if (__builtin_expect(\n"
W3 = "            atomic_load_explicit(&g_parked_count, memory_order_seq_cst) > 0, 0)) {\n"
W4 = "            if (atomic_exchange_explicit(&g_parked_words[i], 0u, memory_order_seq_cst) != 0u) {\n"
T1 = "    if (atomic_exchange(&c->running, 0)) {\n        wake_parked_slot(c->parked_slot);\n        pthread_join"
T2 = "        atomic_store_explicit(&g_parked_words[slot], 0u, memory_order_seq_cst);\n        futex_wake"
def weak(text, how="relaxed"): return text, text.replace("seq_cst", how).replace("order_acquire", "order_" + how)

# What is built, with which options, what is changed in the source, and what the answer has to begin with.
O2 = ["-O2"]
cases = [(" ".join(options), options, [], "YES: ") for options in (O2, ["-O0"], ["-O1"], ["-O3"], ["-Os"], ["-Og"],
    ["-O2", "-mcpu=neoverse-v2"], ["-O3", "-mcpu=neoverse-v2"], ["-O2", "-march=armv8.1-a"],
    ["-O2", "-march=armv8.3-a"], ["-O2", "-mno-outline-atomics"], ["-O0", "-mno-outline-atomics"],
    ["-O2", "-fno-semantic-interposition"], ["-O3", "-fno-semantic-interposition", "-mcpu=neoverse-v2"],
    ["-O2", "-flto"])]
BUSY = "                                recheck_spin ||\n"
SWAP = "atomic_exchange(&c->running, 0)"
both = S1 + S2
for begins, some in {
    "goes to sleep": [
        ("S1 is a plain store", O2, weak(S1)),
        ("S2 without an order", O2, weak(S2)),
        ("S2 only as a release", O2, weak(S2, "release")),
        ("S3 is a plain load", O2, weak(S3)),
        ("S3 as a weaker load", ["-O2", "-march=armv8.3-a"], weak(S3, "acquire")),
        ("S3 before S1", O2, (both + S3, S3 + both)),
        ("S3 before S1, without optimizing", ["-O0"], (both + S3, S3 + both)),
        ("S1 and S2 changed about", O2, (both, S2 + S1)),
        ("S4 is a plain load", O2, (S4, S4.replace("ACQUIRE", "RELAXED"))),
        ("S4 is gone", O2, (S4, "")),
        ("the look at stop is a plain load", O2, weak(STOP)),
        ("the look at stop is gone", O2, (BUSY + S4 + STOP, BUSY + S4.replace(" ||\n", ") {\n")))],
    "has work and wakes it": [
        ("W1 is a plain store", O2, (W1, W1.replace("RELEASE", "RELAXED"))),
        ("W1 after the wake", O2, (W1, "".join(reversed(W1.splitlines(True))))),
        ("W2 without an order", O2, weak(W2)),
        ("W2 without an order, for new CPUs", ["-O2", "-mcpu=neoverse-v2"], weak(W2)),
        ("W2 without an order, for old CPUs", ["-O2", "-mno-outline-atomics"], weak(W2)),
        ("W3 is a plain load", O2, weak(W3)),
        ("W3 as a weaker load", ["-O2", "-march=armv8.3-a"], weak(W3, "acquire")),
        ("W4 without an order", O2, weak(W4))],
    "stops it": [
        ("stop without an order", O2, (T1, T1.replace(SWAP, "atomic_exchange_explicit(&c->running, 0, "
            "memory_order_relaxed)"))),
        ("stop takes back with a plain store", O2, weak(T2))],
}.items(): cases += [(name, options, [change], f"NO: {begins}: ") for name, options, change in some]

bad = 0
for name, options, changes, wanted in cases:
    text = source
    for old, new in changes:
        if text.count(old) != 1 or old == new: sys.exit(f"{name}: the source has this {text.count(old)} times: {old}")
        text = text.replace(old, new)
    (folder / "proxy.c").write_text(text + other + rest)
    library = folder / "libsparknet_roce.so"
    # The options of SparkNet's own Makefile, but for the one of each case.
    subprocess.run([prefix + "gcc", *options, "-std=gnu11", "-Wall", "-Wextra", "-fPIC", "-shared",
        f"-I{sparknet}/include", f"-I{sparknet}/sparknet/oneshot", f"-I{here}/trace/verbs", folder / "proxy.c",
        sparknet / "sparknet/oneshot/_roce_config.c", "-lpthread", "-o", library], check=True)
    run = subprocess.run([sys.executable, here / "sparknet_sleep.py", library], text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, env=os.environ | {"OBJDUMP": prefix + "objdump"})
    last = (run.stdout.strip().splitlines() or ["nothing"])[-1]
    right = last.startswith(wanted) and run.returncode == (wanted != "YES: ")
    bad += not right
    print("ok " if right else "BAD", name, "|", last if right else run.stdout, flush=True)
subprocess.run([prefix + "strip", library], check=True)
run = subprocess.run([sys.executable, here / "sparknet_sleep.py", library], text=True, stderr=subprocess.PIPE,
    env=os.environ | {"OBJDUMP": prefix + "objdump"})
bad += run.returncode != 1 or "strip" not in run.stderr
print("without its names |", run.stderr.strip())
print(f"{len(cases) + 1} libraries, {bad} with a wrong answer")
sys.exit(bad != 0)
