#!/usr/bin/env python3
"""held.py SPARKNET OUT: writes a copy of SparkNet's `_roce_proxy.c` whose threads can be held at chosen places.

A thread that goes to sleep while another one wakes it is a matter of nanoseconds. Here it is one of milliseconds, so
that a test meets it every time. Without the variables below the copy does what the original does.

SPARKNET_HOLD is a list of the places, such as `2,5`. There a thread waits up to SPARKNET_HOLD_US microseconds, each
time as long as chance says. 1 to 5 belong to the thread that sends for the CPUs, before it sleeps: before it says so,
after that, after it is counted, after it has looked whether somebody woke it, and right before it asks the kernel. 6 to
9 belong to whoever wakes it: after the new number is there, after the wake is counted, after it has found somebody
asleep, and before it asks the kernel.

SPARKNET_EARLY=1 lets the thread look for a wake before it says that it sleeps. A CPU that puts loads before older
stores would do the same if the code allowed it. A test has to notice this one.

SPARKNET_STUCK=proxy:N lets that thread do nothing any more from exchange N on, as if nobody woke it. With mesh:N it is
the one that passes writes on, after N rounds in which it had something to do.

When all ends, the copy says how often the thread slept, how often the kernel refused that because the wake had come
already, and how often the thread saw this by itself. `lost` counts how often it slept on although whoever wakes it was
done with that. It looks after 50 ms, and the next exchange wakes it anyway, so a test has to wait for as long."""
import re, sys

HELPERS = r"""
static int held_places(void) {
    static int places = -1;
    if (places < 0) {
        int found = 0;
        const char *list = getenv("SPARKNET_HOLD");
        for (; list != NULL && *list != 0; list++)
            if (*list >= '1' && *list <= '9') found |= 1 << (*list - '0');
        places = found;
    }
    return places;
}
static void held(int place) {
    static __thread unsigned chance = 0;
    if ((held_places() >> place & 1) == 0) return;
    const char *most = getenv("SPARKNET_HOLD_US");
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    chance = chance * 1103515245u + 12345u + (unsigned)now.tv_nsec;
    long us = (long)((chance >> 8) % (unsigned)(most ? atoi(most) + 1 : 1001));
    struct timespec nap = {us / 1000000, us % 1000000 * 1000};
    nanosleep(&nap, NULL);
}
static int held_early(void) { const char *early = getenv("SPARKNET_EARLY"); return early != NULL && *early == '1'; }
static int held_stuck(const char *thread, uint32_t now) {
    const char *stuck = getenv("SPARKNET_STUCK");
    size_t name = strlen(thread);
    return stuck != NULL && strncmp(stuck, thread, name) == 0 && stuck[name] == ':' &&
        now >= (uint32_t)atoi(stuck + name + 1);
}
static struct { unsigned long slept, refused, seen, lost; } held_counts;
static _Atomic uint32_t held_woke; /* The last exchange for which the thread was woken. */
"""
# For each function of v0.8.0: what is there once, and what comes instead.
CHANGES = {
    "static void *proxy_main(void *arg) {": [
        ("        if (seq == c->last_seq) {\n", r"""
        while (held_stuck("proxy", seq) && atomic_load_explicit(&c->running, memory_order_acquire)) usleep(1000);
        if (seq == c->last_seq) {
"""),
        ("                            atomic_store_explicit(parked, 1u, memory_order_seq_cst);\n", r"""
                            uint64_t early = atomic_load_explicit(&g_wake_epoch, memory_order_seq_cst);
                            uint32_t early_seq = __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE);
                            held(1);
                            atomic_store_explicit(parked, 1u, memory_order_seq_cst);
                            held(2);
"""),
        ("                            uint64_t recheck = atomic_load_explicit(&g_wake_epoch, memory_order_seq_cst);\n",
            r"""
                            held(3);
                            uint64_t recheck = atomic_load_explicit(&g_wake_epoch, memory_order_seq_cst);
                            uint32_t recheck_seq = __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE);
                            if (held_early()) { recheck = early; recheck_seq = early_seq; }
                            held(4);
"""),
        ("__atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE) != c->last_seq ||\n",
            "(held_early() ? recheck_seq : __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE)) != c->last_seq ||\n"),
        ("                                seen_wake_epoch = recheck;\n", r"""
                                held_counts.seen++;
                                seen_wake_epoch = recheck;
"""),
        ("                                futex_wait_private(parked, 1u, NULL);\n", r"""
                                held(5);
                                struct timespec most = {0, 50000000};
                                held_counts.slept++;
                                for (;;) {
                                    long said = syscall(SYS_futex, parked, FUTEX_WAIT_PRIVATE, 1u, &most, NULL, 0);
                                    if (said != 0 && errno == EAGAIN) held_counts.refused++;
                                    if (said == 0 || errno != ETIMEDOUT) break;
                                    int32_t missed = (int32_t)(atomic_load(&held_woke) - c->last_seq);
                                    if (missed <= 0 || atomic_load(parked) == 0) continue;
                                    held_counts.lost++;
                                    break;
                                }
"""),
    ],
    "int roce_host_op(roce_ctx_t *c, uint32_t seq, uint32_t raw_nbytes, uint64_t timeout_us) {": [
        ("    roce_wake_all();\n", "    held(6);\n    roce_wake_all();\n    atomic_store(&held_woke, seq);\n"),
    ],
    "void roce_wake_all(void) {": [
        ("    atomic_fetch_add_explicit(&g_wake_epoch, 1u, memory_order_seq_cst);\n",
            "    atomic_fetch_add_explicit(&g_wake_epoch, 1u, memory_order_seq_cst);\n    held(7);\n"),
        ("        for (int i = 0; i < hi; i++) {\n", "        held(8);\n        for (int i = 0; i < hi; i++) {\n"),
        ("                futex_wake_private(&g_parked_words[i]);\n",
            "                held(9);\n                futex_wake_private(&g_parked_words[i]);\n"),
    ],
    "static void *mesh_relay_main(void *arg) {": [
        ("        if (did_work) {\n            idle_iters = 0u;\n", r"""
        static uint32_t held_rounds = 0;
        held_rounds += did_work != 0;
        while (held_stuck("mesh", held_rounds) && atomic_load_explicit(&m->running, memory_order_acquire))
            usleep(1000);
        if (did_work) {
            idle_iters = 0u;
"""),
    ],
    "void roce_destroy(roce_ctx_t *c) {": [
        ("    roce_stop(c);\n", r"""
    roce_stop(c);
    if (getenv("SPARKNET_HOLD") != NULL)
        printf("slept %lu, refused %lu, seen before %lu, lost %lu\n", held_counts.slept, held_counts.refused,
            held_counts.seen, held_counts.lost);
"""),
    ],
}

def main():
    source, out = sys.argv[1:]
    with open(source) as file: text = file.read()
    for function, changes in CHANGES.items():
        if text.count("\n" + function + "\n") != 1: sys.exit(f"held.py: this isn't v0.8.0: {function}")
        start = text.index("\n" + function + "\n") + 1
        end = text.index("\n}\n", start)
        body = text[start:end]
        for old, new in changes:
            if body.count(old) != 1: sys.exit(f"held.py: this isn't v0.8.0: {body.count(old)} times {old.strip()}")
            body = body.replace(old, new.lstrip("\n"))
        text = text[:start] + body + text[end:]
    # The helpers go behind the last header.
    last = [found.end() for found in re.finditer(r"^#include <.*\n", text, re.M)][-1]
    with open(out, "w") as file: file.write(text[:last] + HELPERS + text[last:])

main()
