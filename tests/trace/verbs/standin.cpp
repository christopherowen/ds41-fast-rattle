// A stand-in for libibverbs that joins four processes on one computer through a shared file. A thread in each process
// plays the network card: it reads what is posted, passes it on, and writes what arrives into the memory of its
// process.
//
// What it promises is what RDMA promises: the messages of one queue pair land in order, each only after all of the one
// before. The bytes of one message land in any order. Nothing is promised between two queue pairs, and all may be late.
// The bytes to send are read long after the call that posts them, but before its completion.
//
// It refuses what a card refuses: unknown keys, ranges outside a region, too much inline data, a full send queue, a
// wrong step from state to state, an address or number that isn't the other side's. Settings from the environment:
//   RING_SEA=FILE      the shared file, made by the first process
//   RING_RANK=0..3
//   RING_SEED=N        what order and delays to choose
//   RING_DELAY=US      the longest delay of a part, 30 if not given
//   RING_SLOW=N,US     queue pair N of each process is late by US more
//   RING_LATE=N,US     what this process sends to rank N goes out US after it was posted, or later
//   RING_FAIL=CALL:N   the Nth call of CALL fails: a function without `ibv_`, or `wc` (a completion with an error),
//                      `cut` (the cable is pulled after N messages: they end with an error), `mute` (they don't end),
//                      `pull` (the same for one cable of a ring, and its other end sees it too), or `note` (the
//                      number that comes with a message is another one)
//   RING_APART=1       it is wrong if two ranks send long messages to the same one at once
//   RING_CABLES=1      there is no switch: each process has four devices, two for each cable to a neighbour
//   RING_CABLING=W:N   how somebody plugged them in: `missing` (there is no cable from rank N to the next one), or
//                      `swapped` (the two at rank N are in each other's port)
//   RING_LOCKED=1      memory is refused if this process may not lock so much (`ulimit -l`), as Linux does for a card
//   RING_TRACE=FILE    gets a line for each call
#include <infiniband/verbs.h>

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr unsigned kRanks = 4, kPairs = 64, kMostDevices = 4;
constexpr uint64_t kPipe = 1u << 20, kPart = 48u << 10;
constexpr uint32_t kFirst = 0x100;  // Numbers of queue pairs begin here: `kFirst + rank * kPairs + index`.

struct Pair {
    std::atomic<uint64_t> written, read;  // Bytes in the pipe.
    std::atomic<uint64_t> done;           // Messages that the other side has finished.
    std::atomic<uint32_t> refused;        // What status the other side ends them with.
    std::atomic<uint32_t> state, dest, rq_psn, sq_psn, device;
    alignas(64) char pipe[kPipe];
};
struct Sea {
    std::atomic<uint32_t> ready;
    std::atomic<uint32_t> sending[kRanks][kRanks];  // How many long messages are on their way, from whom to whom.
    alignas(4096) Pair pairs[kRanks * kPairs];
};

struct Part {
    uint32_t bytes, message_bytes;  // Of this part, and of its message.
    uint64_t to;
    uint32_t key, imm;
    uint32_t with_imm, last;
};

struct Waiting {
    uint64_t name;
    ibv_wr_opcode op;
    bool signaled;
    uint64_t from, to;
    uint32_t bytes, key, imm;
    uint64_t posted;
    bool is_inline;
    std::string copy;
};

struct Cq {
    ibv_cq pub{}; std::mutex lock; std::deque<ibv_wc> entries; int event_write = -1; bool armed = false; int events = 0;
};
struct Region { ibv_mr pub{}; int access = 0; };
struct Qp {
    ibv_qp pub{};
    ibv_qp_cap cap{};
    unsigned index = 0;
    std::mutex lock;
    std::deque<Waiting> queue;    // Posted, not yet read.
    std::deque<Waiting> flying;   // Sent, not yet known to have landed.
    uint64_t offset = 0;          // How much of the first in `queue` is sent.
    uint64_t sent = 0, finished = 0;
    uint32_t in_use = 0, unpolled = 0;  // Places taken in the send queue, and those that a completion will free.
    std::deque<uint64_t> receives;
    uint64_t hold_until = 0, late_until = 0;
    uint32_t error = 0;
    uint64_t slow_us = 0;
    std::vector<std::pair<Part, std::string>> parts;  // Arrived, not yet in memory.
};
struct Context { ibv_context pub{}; unsigned device = 0; };

struct Device { const char* name; };
const Device kDevices[kMostDevices] = {{"rocep1s0f0"}, {"roceP2p1s0f0"}, {"rocep1s0f1"}, {"roceP2p1s0f1"}};

// None of these is ever destroyed, as a program may stop at any time, with all its threads running.
std::recursive_mutex g_lock;  // Guards the lists below. The card holds it while it works on a queue pair.
std::vector<Qp*>& g_pairs = *new std::vector<Qp*>;
std::map<uint32_t, Region*>& g_regions = *new std::map<uint32_t, Region*>;
int g_contexts = 0, g_domains = 0, g_cqs = 0, g_channels = 0;
uint32_t g_next_key = 0x1100;
Sea* g_sea = nullptr;
unsigned g_rank = 0;
unsigned g_late_rank = ~0u;
uint64_t g_late_us = 0;
uint64_t g_delay_us = 30, g_messages = 0, g_cut_after = ~0ull, g_pull_after = ~0ull;
bool g_mute = false, g_apart = false, g_cables = false;
std::string g_cabling;
unsigned g_cabling_at = ~0u;
std::atomic<bool> g_run{false};
std::thread* g_card = nullptr;
FILE* g_trace = nullptr;
std::mutex g_trace_lock;

struct Random {
    uint64_t state = 1;
    uint64_t next() {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state * 0x2545F4914F6CDD1Dull;
    }
    uint64_t below(uint64_t n) { return n ? (next() >> 11) % n : 0; }
} g_random, g_poll_random;

uint64_t now_us() {
    timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return uint64_t(t.tv_sec) * 1000000u + uint64_t(t.tv_nsec) / 1000u;
}

__attribute__((format(printf, 1, 2))) void trace(const char* format, ...) {
    if (!g_trace) return;
    std::lock_guard<std::mutex> hold(g_trace_lock);
    va_list args; va_start(args, format); vfprintf(g_trace, format, args); va_end(args);
    fputc('\n', g_trace);
}

// A call that no correct program makes.
__attribute__((format(printf, 1, 2))) int wrong(const char* format, ...) {
    char text[300];
    va_list args; va_start(args, format); vsnprintf(text, sizeof text, format, args); va_end(args);
    trace("WRONG %s", text);
    fprintf(stderr, "[verbs %u] WRONG %s\n", g_rank, text);
    return EINVAL;
}

struct Failure { std::string call; uint64_t nth = 0; };
Failure& g_fail = *new Failure;
std::map<std::string, uint64_t>& g_calls = *new std::map<std::string, uint64_t>;
bool fails(const char* call) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    const uint64_t nth = ++g_calls[call];
    if (g_fail.call != call || g_fail.nth != nth) return false;
    trace("FAIL %s", call);
    errno = ENOMEM;
    return true;
}

Pair& pair_of(uint32_t number) { return g_sea->pairs[number - kFirst]; }
uint32_t rank_of(uint32_t number) { return (number - kFirst) / kPairs; }

void complete(Cq* cq, const ibv_wc& entry) {
    std::lock_guard<std::mutex> hold(cq->lock);
    if (cq->entries.size() >= size_t(cq->pub.cqe)) { wrong("a completion queue overflows"); abort(); }
    cq->entries.push_back(entry);
    if (cq->armed && cq->event_write >= 0) {
        cq->armed = false;
        cq->events++;
        uintptr_t which = reinterpret_cast<uintptr_t>(cq);
        if (write(cq->event_write, &which, sizeof which) != sizeof which) abort();
    }
}

void end_send(Qp* qp, const Waiting& sent, uint32_t status) {
    qp->unpolled++;
    if (!sent.signaled && status == 0) return;
    ibv_wc entry{};
    entry.wr_id = sent.name;
    entry.status = ibv_wc_status(status);
    entry.opcode = IBV_WC_RDMA_WRITE;
    entry.qp_num = qp->pub.qp_num;
    // Taking this entry frees the places of all up to it.
    entry.vendor_err = qp->unpolled;
    qp->unpolled = 0;
    complete(reinterpret_cast<Cq*>(qp->pub.send_cq), entry);
}

void break_pair(Qp* qp, uint32_t status) {
    qp->error = status;
    qp->pub.state = IBV_QPS_ERR;
    while (!qp->flying.empty()) {
        end_send(qp, qp->flying.front(), status); qp->flying.pop_front(); status = IBV_WC_WR_FLUSH_ERR;
    }
    while (!qp->queue.empty()) {
        end_send(qp, qp->queue.front(), status); qp->queue.pop_front(); status = IBV_WC_WR_FLUSH_ERR;
    }
}

// Pulls the cable at the first port. The cards at both ends give up.
void pull(uint64_t now) {
    static uint64_t since = 0;
    if (g_messages < g_pull_after) return;
    if (since == 0) { since = now; trace("cut the first cable"); }
    if (now < since + 20000) return;
    for (Qp* qp : g_pairs) {
        Pair& mine = pair_of(qp->pub.qp_num);
        if (mine.device / 2 != 0 || mine.dest == 0) continue;
        if (qp->pub.state != IBV_QPS_ERR) break_pair(qp, IBV_WC_RETRY_EXC_ERR);
        mine.refused.store(IBV_WC_RETRY_EXC_ERR, std::memory_order_release);
        pair_of(mine.dest).refused.store(IBV_WC_RETRY_EXC_ERR, std::memory_order_release);
    }
}
bool is_pulled(const Qp* qp) { return g_messages >= g_pull_after && pair_of(qp->pub.qp_num).device / 2 == 0; }

Region* region_with(uint32_t key, uint64_t from, uint64_t bytes, int access) {
    auto it = g_regions.find(key);
    if (it == g_regions.end()) return nullptr;
    const uint64_t start = reinterpret_cast<uint64_t>(it->second->pub.addr), size = it->second->pub.length;
    if ((it->second->access & access) != access || from < start || bytes > size || from - start > size - bytes)
        return nullptr;
    return it->second;
}

// Sends one part of what a queue pair has to send.
bool send_some(Qp* qp, Random& random, uint64_t now) {
    if (qp->pub.state != IBV_QPS_RTS || qp->queue.empty() || now < qp->hold_until) return false;
    if (g_messages >= g_cut_after) {
        if (!g_mute && now > qp->hold_until + 20000) {
            trace("cut pair=%u", qp->index); break_pair(qp, IBV_WC_RETRY_EXC_ERR);
        }
        return false;
    }
    if (is_pulled(qp)) return false;
    Pair& mine = pair_of(qp->pub.qp_num);
    Waiting& next = qp->queue.front();
    if (g_late_us && rank_of(mine.dest.load()) == g_late_rank && now < next.posted + g_late_us) return false;
    Part part{};
    part.bytes = uint32_t(std::min<uint64_t>(kPart, next.bytes - qp->offset));
    part.message_bytes = next.bytes;
    part.to = next.to + qp->offset;
    part.key = next.key; part.imm = next.imm; part.with_imm = next.op == IBV_WR_RDMA_WRITE_WITH_IMM;
    part.last = qp->offset + part.bytes == next.bytes;
    const uint64_t need = sizeof part + ((uint64_t(part.bytes) + 7) & ~7ull);
    const uint64_t at = mine.written.load(std::memory_order_relaxed);
    if (kPipe - (at - mine.read.load(std::memory_order_acquire)) < need) return false;
    auto put = [&](uint64_t where, const char* from, uint64_t count) {
        const uint64_t start = where % kPipe, first = std::min(count, kPipe - start);
        memcpy(mine.pipe + start, from, first);
        memcpy(mine.pipe, from + first, count - first);
    };
    if (qp->offset == 0 && next.bytes >= kPart) {
        const uint32_t to = rank_of(mine.dest.load());
        g_sea->sending[g_rank][to].fetch_add(1);
        for (uint32_t other = 0; other < kRanks; ++other)
            if (g_apart && other != g_rank && g_sea->sending[other][to].load() != 0)
                wrong("%u and %u send to %u at once", other, g_rank, to);
    }
    put(at, reinterpret_cast<const char*>(&part), sizeof part);
    put(at + sizeof part, (next.is_inline ? next.copy.data() : reinterpret_cast<const char*>(next.from)) + qp->offset,
        part.bytes);
    mine.written.store(at + need, std::memory_order_release);
    qp->offset += part.bytes;
    if (part.last) {
        qp->flying.push_back(std::move(next));
        qp->queue.pop_front();
        qp->offset = 0;
        qp->sent++;
        g_messages++;
    }
    qp->hold_until = now + random.below(g_delay_us + 1) + (part.last ? qp->slow_us : 0);
    return true;
}

// Ends what the other side says it has.
bool finish_some(Qp* qp, Random& random) {
    if (qp->flying.empty()) return false;
    Pair& mine = pair_of(qp->pub.qp_num);
    if (mine.done.load(std::memory_order_acquire) > qp->finished) {
        if (random.below(3) == 0) return true;  // Later.
        uint32_t status = 0;
        if (fails("wc")) status = IBV_WC_RETRY_EXC_ERR;
        if (status != 0) { break_pair(qp, status); return true; }
        end_send(qp, qp->flying.front(), 0);
        qp->flying.pop_front();
        qp->finished++;
        return true;
    }
    const uint32_t refused = mine.refused.load(std::memory_order_acquire);
    if (refused != 0) { break_pair(qp, refused); return true; }
    return false;
}

void land(const Part& part, const std::string& bytes, Random& random) {
    char* to = reinterpret_cast<char*>(part.to);
    if (part.bytes == 8 && part.to % 8 == 0) {
        uint64_t word;
        memcpy(&word, bytes.data(), 8);
        __atomic_store_n(reinterpret_cast<uint64_t*>(to), word, __ATOMIC_RELEASE);
        return;
    }
    // A card writes a line of the cache at once. Whoever looks at its last word has the others too.
    if (part.bytes >= 8 && part.to / 64 == (part.to + part.bytes - 1) / 64) {
        const size_t before = part.bytes - 8;
        memcpy(to, bytes.data(), before);
        uint64_t word;
        memcpy(&word, bytes.data() + before, 8);
        if ((part.to + before) % 8 == 0)
            __atomic_store_n(reinterpret_cast<uint64_t*>(to + before), word, __ATOMIC_RELEASE);
        else memcpy(to + before, &word, 8);
        return;
    }
    // The end first, now and then.
    const size_t half = random.below(2) ? bytes.size() / 2 : 0;
    memcpy(to + half, bytes.data() + half, bytes.size() - half);
    memcpy(to, bytes.data(), half);
}

// Takes parts that the other side sent, and writes them to memory: those of one message in any order, then the next
// message.
bool receive_some(Qp* qp, Random& random, uint64_t now) {
    if ((qp->pub.state != IBV_QPS_RTR && qp->pub.state != IBV_QPS_RTS) || now < qp->late_until) return false;
    if (g_messages >= g_cut_after || is_pulled(qp)) return false;
    Pair& mine = pair_of(qp->pub.qp_num);
    const uint32_t dest = mine.dest.load(std::memory_order_relaxed);
    Pair& theirs = pair_of(dest);
    if (theirs.state.load(std::memory_order_acquire) != IBV_QPS_RTS) return false;
    if (theirs.dest.load() != qp->pub.qp_num) {
        wrong("pair %u is joined to one that isn't joined to it", qp->index); break_pair(qp, IBV_WC_RETRY_EXC_ERR);
        return true;
    }
    if (theirs.sq_psn.load() != mine.rq_psn.load()) {
        wrong("pair %u expects other packet numbers", qp->index); break_pair(qp, IBV_WC_RETRY_EXC_ERR); return true;
    }
    const uint64_t end = theirs.written.load(std::memory_order_acquire);
    uint64_t at = theirs.read.load(std::memory_order_relaxed);
    auto get = [&](uint64_t where, char* to, uint64_t count) {
        const uint64_t start = where % kPipe, first = std::min(count, kPipe - start);
        memcpy(to, theirs.pipe + start, first);
        memcpy(to + first, theirs.pipe, count - first);
    };
    bool any = false;
    while (at < end && (qp->parts.empty() || !qp->parts.back().first.last)) {
        Part part;
        get(at, reinterpret_cast<char*>(&part), sizeof part);
        std::string bytes(part.bytes, '\0');
        get(at + sizeof part, bytes.data(), part.bytes);
        at += sizeof part + ((uint64_t(part.bytes) + 7) & ~7ull);
        qp->parts.emplace_back(part, std::move(bytes));
        any = true;
    }
    theirs.read.store(at, std::memory_order_release);
    if (qp->parts.empty()) return any;
    const bool whole = qp->parts.back().first.last;
    const Part last = qp->parts.back().first;
    if (whole && last.with_imm && qp->receives.empty()) return any;  // The sender tries again until there is a place.
    if (!whole && qp->parts.size() < 2) return any;
    for (size_t i = qp->parts.size() - 1; i > 0; --i) std::swap(qp->parts[i], qp->parts[random.below(i + 1)]);
    while (!qp->parts.empty()) {
        const Part& part = qp->parts.back().first;
        const Region* open = region_with(part.key, part.to, part.bytes, IBV_ACCESS_REMOTE_WRITE);
        if (part.bytes != 0 && (!open || open->pub.pd != qp->pub.pd)) {
            wrong("pair %u gets %u bytes for a place that isn't open", qp->index, part.bytes);
            theirs.refused.store(IBV_WC_REM_ACCESS_ERR, std::memory_order_release);
            break_pair(qp, IBV_WC_WR_FLUSH_ERR);
            return true;
        }
        land(part, qp->parts.back().second, random);
        qp->parts.pop_back();
        if (!whole && random.below(2)) break;
    }
    if (whole && qp->parts.empty()) {
        if (last.message_bytes >= kPart) g_sea->sending[rank_of(dest)][g_rank].fetch_sub(1);
        if (last.with_imm) {
            ibv_wc entry{};
            entry.wr_id = qp->receives.front();
            qp->receives.pop_front();
            entry.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
            entry.byte_len = last.message_bytes;
            entry.imm_data = fails("note") ? last.imm ^ htonl(1) : last.imm;
            entry.wc_flags = IBV_WC_WITH_IMM;
            entry.qp_num = qp->pub.qp_num;
            complete(reinterpret_cast<Cq*>(qp->pub.recv_cq), entry);
        }
        theirs.done.fetch_add(1, std::memory_order_release);
    }
    qp->late_until = now + random.below(g_delay_us + 1);
    return true;
}

void play_card() {
    Random random = g_random;
    unsigned idle = 0;
    while (g_run.load(std::memory_order_acquire)) {
        bool any = false;
        {
            std::lock_guard<std::recursive_mutex> hold(g_lock);
            const uint64_t now = now_us();
            pull(now);
            const size_t count = g_pairs.size(), start = random.below(count);
            for (size_t i = 0; i < count; ++i) {
                Qp* qp = g_pairs[(start + i) % count];
                std::lock_guard<std::mutex> own(qp->lock);
                if (qp->error != 0 && qp->flying.empty() && qp->queue.empty()) continue;
                any |= receive_some(qp, random, now);
                any |= send_some(qp, random, now);
                any |= finish_some(qp, random);
            }
        }
        if (any) { idle = 0; continue; }
        if (++idle < 50) sched_yield(); else usleep(idle < 2000 ? 20 : 200);
    }
}

void at_end() {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    trace("left contexts=%d domains=%d queues=%d channels=%d pairs=%zu regions=%zu", g_contexts, g_domains, g_cqs,
        g_channels,
          g_pairs.size(), g_regions.size());
    if (g_trace) fflush(g_trace);
}

const char* setting(const char* name) { const char* value = getenv(name); return value && *value ? value : nullptr; }

unsigned g_slow_pair = ~0u;
uint64_t g_slow_us = 0;

void begin() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* file = setting("RING_SEA");
        const char* rank = setting("RING_RANK");
        if (!file || !rank) { fprintf(stderr, "verbs: RING_SEA and RING_RANK must be set\n"); exit(2); }
        g_rank = unsigned(atoi(rank)) % kRanks;
        const uint64_t seed = setting("RING_SEED") ? strtoull(setting("RING_SEED"), nullptr, 10) : 1;
        g_random.state = (seed * 4 + g_rank + 1) * 0x9E3779B97F4A7C15ull | 1;
        g_poll_random.state = g_random.state ^ 0x5555555555ull;
        if (const char* delay = setting("RING_DELAY")) g_delay_us = strtoull(delay, nullptr, 10);
        g_apart = setting("RING_APART") != nullptr;
        g_cables = setting("RING_CABLES") != nullptr;
        if (const char* cabling = setting("RING_CABLING")) {
            const char* colon = strchr(cabling, ':');
            if (!colon) { fprintf(stderr, "standin: RING_CABLING=%s\n", cabling); exit(9); }
            g_cabling.assign(cabling, size_t(colon - cabling)); g_cabling_at = unsigned(atoi(colon + 1));
        }
        if (const char* slow = setting("RING_SLOW")) sscanf(slow, "%u,%lu", &g_slow_pair, &g_slow_us);
        if (const char* late = setting("RING_LATE")) sscanf(late, "%u,%lu", &g_late_rank, &g_late_us);
        if (const char* fail = setting("RING_FAIL")) {
            const char* colon = strchr(fail, ':');
            g_fail.call.assign(fail, colon ? size_t(colon - fail) : strlen(fail));
            g_fail.nth = colon ? strtoull(colon + 1, nullptr, 10) : 1;
            if (g_fail.call == "cut" || g_fail.call == "mute") {
                g_cut_after = g_fail.nth; g_mute = g_fail.call == "mute";
            }
            if (g_fail.call == "pull") g_pull_after = g_fail.nth;
        }
        if (const char* path = setting("RING_TRACE")) g_trace = fopen(path, "w");
        const int fd = open(file, O_RDWR | O_CREAT, 0600);
        if (fd < 0 || ftruncate(fd, sizeof(Sea)) != 0) { perror("verbs: the shared file"); exit(2); }
        void* at = mmap(nullptr, sizeof(Sea), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (at == MAP_FAILED) { perror("verbs: the shared file"); exit(2); }
        g_sea = static_cast<Sea*>(at);
        atexit(at_end);
    });
}

void start_card() {
    if (g_run.exchange(true)) return;
    g_card = new std::thread(play_card);
}
void stop_card() {
    if (!g_run.exchange(false)) return;
    g_card->join();
}

int poll_cq(ibv_cq* pub, int count, ibv_wc* entries) {
    if (fails("poll_cq")) return -1;
    Cq* cq = reinterpret_cast<Cq*>(pub);
    int got = 0;
    ibv_wc taken[16];
    {
        std::lock_guard<std::mutex> hold(cq->lock);
        // A card may hand over fewer than there are.
        while (got < count && got < 16 && !cq->entries.empty()) {
            entries[got] = taken[got] = cq->entries.front();
            cq->entries.pop_front();
            got++;
            if (g_poll_random.below(4) == 0) break;
        }
    }
    for (int i = 0; i < got; ++i) {
        if (taken[i].opcode != IBV_WC_RDMA_WRITE) continue;
        std::lock_guard<std::recursive_mutex> hold(g_lock);
        for (Qp* qp : g_pairs) {
            if (qp->pub.qp_num != taken[i].qp_num) continue;
            std::lock_guard<std::mutex> own(qp->lock);
            qp->in_use -= taken[i].vendor_err;
        }
        entries[i].vendor_err = 0;
        // With an error only these fields mean anything.
        if (entries[i].status != IBV_WC_SUCCESS) {
            entries[i].opcode = ibv_wc_opcode(0x7F); entries[i].byte_len = 0xDEAD;
        }
    }
    return got;
}

int req_notify_cq(ibv_cq* pub, int) {
    if (fails("req_notify_cq")) return ENOMEM;
    Cq* cq = reinterpret_cast<Cq*>(pub);
    std::lock_guard<std::mutex> hold(cq->lock);
    cq->armed = true;
    return 0;
}

// An address as `what it is part of + how far in`, so that two runs compare.
std::string place(uint64_t address, uint32_t key) {
    auto it = g_regions.find(key);
    if (it == g_regions.end()) return "?";
    return std::to_string(address - reinterpret_cast<uint64_t>(it->second->pub.addr)) + "/"
        + std::to_string(it->second->pub.length);
}

int post_send(ibv_qp* pub, ibv_send_wr* first, ibv_send_wr** bad) {
    std::lock_guard<std::recursive_mutex> hold_all(g_lock);
    Qp* qp = reinterpret_cast<Qp*>(pub);
    std::lock_guard<std::mutex> hold(qp->lock);
    for (ibv_send_wr* wr = first; wr; wr = wr->next) {
        *bad = wr;
        if (fails("post_send")) return ENOMEM;
        if (qp->pub.state == IBV_QPS_ERR) {
            trace("post pair=%u broken", qp->index); if (qp->in_use >= qp->cap.max_send_wr) return ENOMEM;
        }
        else if (qp->pub.state != IBV_QPS_RTS) return wrong("post_send to pair %u that isn't ready", qp->index);
        if (wr->opcode != IBV_WR_RDMA_WRITE && wr->opcode != IBV_WR_RDMA_WRITE_WITH_IMM)
            return wrong("operation %d", int(wr->opcode));
        if (wr->num_sge < 0 || uint32_t(wr->num_sge) > qp->cap.max_send_sge) return wrong("%d pieces", wr->num_sge);
        if (qp->in_use >= qp->cap.max_send_wr) { trace("post pair=%u full", qp->index); return ENOMEM; }
        Waiting next{};
        next.name = wr->wr_id; next.op = wr->opcode; next.signaled = (wr->send_flags & IBV_SEND_SIGNALED) != 0;
        next.is_inline = (wr->send_flags & IBV_SEND_INLINE) != 0;
        next.posted = now_us();
        next.to = wr->wr.rdma.remote_addr; next.key = wr->wr.rdma.rkey; next.imm = wr->imm_data;
        std::string from = "inline";
        if (wr->num_sge == 1) {
            const ibv_sge& piece = wr->sg_list[0];
            next.bytes = piece.length; next.from = piece.addr;
            if (next.is_inline) {
                if (piece.length > qp->cap.max_inline_data) return wrong("%u bytes inline", piece.length);
                next.copy.assign(reinterpret_cast<const char*>(piece.addr), piece.length);
            } else {
                Region* region = region_with(piece.lkey, piece.addr, piece.length, 0);
                if (!region || region->pub.pd != qp->pub.pd)
                    return wrong("pair %u sends from an unknown place", qp->index);
                from = place(piece.addr, piece.lkey);
            }
        }
        uint64_t word = 0;
        if (next.is_inline && next.bytes == 8) memcpy(&word, next.copy.data(), 8);
        trace("post pair=%u op=%d bytes=%u from=%s signaled=%d name=%lx imm=%x word=%lx to=%llx", qp->index,
            int(next.op), next.bytes, from.c_str(),
              int(next.signaled), next.name, next.op == IBV_WR_RDMA_WRITE_WITH_IMM ? ntohl(next.imm) : 0u, word,
                  next.to & 0xFFFFFFFFFFFFull);
        qp->in_use++;
        if (qp->pub.state == IBV_QPS_ERR) end_send(qp, next, IBV_WC_WR_FLUSH_ERR);
            else qp->queue.push_back(std::move(next));
    }
    *bad = nullptr;
    return 0;
}

int post_recv(ibv_qp* pub, ibv_recv_wr* first, ibv_recv_wr** bad) {
    std::lock_guard<std::recursive_mutex> hold_all(g_lock);
    Qp* qp = reinterpret_cast<Qp*>(pub);
    std::lock_guard<std::mutex> hold(qp->lock);
    for (ibv_recv_wr* wr = first; wr; wr = wr->next) {
        *bad = wr;
        if (fails("post_recv")) return ENOMEM;
        if (qp->pub.state == IBV_QPS_RESET) return wrong("post_recv to pair %u that isn't set up", qp->index);
        if (qp->receives.size() >= qp->cap.max_recv_wr)
            return wrong("pair %u has too many places to receive", qp->index);
        qp->receives.push_back(wr->wr_id);
    }
    *bad = nullptr;
    return 0;
}

unsigned devices() { return g_cables ? kMostDevices : 2; }
// The network that a device is in. Behind a switch it is one for each rail. Of a ring's cables, number `i` goes from
// rank `i` to the next one, and it has a network for each of the two devices at a port. The first port leads on from
// the even ranks and back from the odd ones, so nothing may take for granted which one it is.
unsigned cable_of(unsigned rank, unsigned device) {
    return !g_cables ? 0 : (device / 2 == rank % 2) ? rank : (rank + 3) % kRanks;
}
// The cable that is really in the port of a device, or none.
int wire_of(unsigned rank, unsigned device) {
    const bool swapped = g_cabling == "swapped" && rank == g_cabling_at;
    const unsigned cable = cable_of(rank, swapped ? device ^ 2 : device);
    return g_cabling == "missing" && cable == g_cabling_at ? -1 : int(cable);
}
void gid_of(unsigned rank, unsigned device, ibv_gid* gid) {
    memset(gid->raw, 0, 16);
    gid->raw[10] = gid->raw[11] = 0xFF;
    gid->raw[12] = 10; gid->raw[13] = uint8_t(100 + device % 2); gid->raw[14] = uint8_t(cable_of(rank, device));
        gid->raw[15] = uint8_t(11 + rank);
}
// Where a device has its address. In a ring of cables one of them had it taken away and given back.
int gid_index(unsigned rank, unsigned device) { return g_cables && rank == 2 && device == 1 ? 4 : 3; }

}  // namespace

extern "C" {

ibv_device** ibv_get_device_list(int* count) {
    begin();
    trace("get_device_list");
    if (fails("get_device_list")) return nullptr;
    auto** list = static_cast<ibv_device**>(calloc(kMostDevices + 1, sizeof(ibv_device*)));
    for (unsigned i = 0; i < devices(); ++i) list[i] = reinterpret_cast<ibv_device*>(const_cast<Device*>(&kDevices[i]));
    if (count) *count = int(devices());
    return list;
}
void ibv_free_device_list(ibv_device** list) { free(list); }
const char* ibv_get_device_name(ibv_device* device) { return reinterpret_cast<const Device*>(device)->name; }

ibv_context* ibv_open_device(ibv_device* device) {
    trace("open_device %s", ibv_get_device_name(device));
    if (fails("open_device")) return nullptr;
    auto* context = new Context;
    context->device = unsigned(reinterpret_cast<const Device*>(device) - kDevices);
    context->pub.device = device;
    context->pub.ops.poll_cq = poll_cq;
    context->pub.ops.req_notify_cq = req_notify_cq;
    context->pub.ops.post_send = post_send;
    context->pub.ops.post_recv = post_recv;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    g_contexts++;
    return &context->pub;
}
int ibv_close_device(ibv_context* pub) {
    trace("close_device");
    bool last;
    { std::lock_guard<std::recursive_mutex> hold(g_lock); last = --g_contexts == 0; }
    if (last) stop_card();
    delete reinterpret_cast<Context*>(pub);
    return 0;
}

int ibv_query_gid(ibv_context* pub, uint8_t port, int index, ibv_gid* gid) {
    trace("query_gid port=%u index=%d", port, index);
    if (fails("query_gid")) return -1;
    if (g_cables && port == 1 && index >= 0) {
        ibv_gid_entry entry;
        const int none = ibv_query_gid_ex(pub, port, unsigned(index), &entry, 0);
        if (none == 0) *gid = entry.gid;
        return none == 0 ? 0 : -1;
    }
    if (port != 1 || index != 3) { wrong("address %d of port %u", index, port); return -1; }
    gid_of(g_rank, reinterpret_cast<Context*>(pub)->device, gid);
    return 0;
}
int ibv_query_gid_ex(ibv_context* pub, uint32_t port, uint32_t index, ibv_gid_entry* entry, uint32_t flags) {
    trace("query_gid_ex port=%u index=%u", port, index);
    if (fails("query_gid_ex")) return EIO;
    if (port != 1 || flags != 0) return wrong("address %u of port %u", index, port);
    const unsigned device = reinterpret_cast<Context*>(pub)->device;
    memset(entry, 0, sizeof *entry);
    entry->gid_index = index; entry->port_num = port; entry->ndev_ifindex = 2 + device;
    // First come two addresses of the link itself, and then the real one for each version of the protocol.
    const int own = gid_index(g_rank, device);
    if (index < 2) {
        entry->gid.raw[0] = 0xFE; entry->gid.raw[1] = 0x80; entry->gid.raw[15] = uint8_t(1 + g_rank);
    } else if (int(index) == own - 1 || int(index) == own) gid_of(g_rank, device, &entry->gid);
    else return ENODATA;
    entry->gid_type = index == 1 || int(index) == own ? IBV_GID_TYPE_ROCE_V2 : IBV_GID_TYPE_ROCE_V1;
    return 0;
}
int ibv_query_port(ibv_context* context, uint8_t port, ibv_port_attr* attr) {
    trace("query_port port=%u", port);
    if (fails("query_port")) return EIO;
    if (port != 1) return wrong("port %u", port);
    memset(attr, 0, sizeof *attr);
    const bool dark = g_cables && wire_of(g_rank, reinterpret_cast<Context*>(context)->device) < 0;
    attr->state = dark ? IBV_PORT_DOWN : IBV_PORT_ACTIVE;
    attr->max_mtu = attr->active_mtu = IBV_MTU_4096; attr->gid_tbl_len = 255;
        attr->max_msg_sz = 1u << 30;
    return 0;
}
const char* ibv_wc_status_str(ibv_wc_status status) {
    switch (status) {
        case IBV_WC_SUCCESS: return "success";
        case IBV_WC_WR_FLUSH_ERR: return "Work Request Flushed Error";
        case IBV_WC_REM_ACCESS_ERR: return "remote access error";
        case IBV_WC_RETRY_EXC_ERR: return "transport retry counter exceeded";
    }
    return "unknown";
}

struct Domain { ibv_pd pub; int users; };
ibv_pd* ibv_alloc_pd(ibv_context* context) {
    trace("alloc_pd");
    if (fails("alloc_pd")) return nullptr;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    g_domains++;
    return &(new Domain{{context, 0}, 0})->pub;
}
int ibv_dealloc_pd(ibv_pd* pub) {
    trace("dealloc_pd");
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    auto* domain = reinterpret_cast<Domain*>(pub);
    if (domain->users != 0) { wrong("dealloc_pd with %d users", domain->users); return EBUSY; }
    g_domains--;
    delete domain;
    return 0;
}

}  // extern "C"

namespace {
std::atomic<uint64_t> g_locked{0};  // Bytes in all regions, in whole pages. A page in two regions counts twice.

uint64_t in_pages(const void* address, size_t bytes) {
    const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE)), start = uint64_t(address) / page * page;
    return (uint64_t(address) + bytes - start + page - 1) / page * page;
}

/// `ib_umem_get` in Linux: more than RLIMIT_MEMLOCK is for processes with CAP_IPC_LOCK, number 14.
bool may_lock(uint64_t bytes) {
    static const bool asked = setting("RING_LOCKED") != nullptr;
    if (!asked) return true;
    unsigned long long capabilities = 0;
    if (std::FILE* status = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, status)) std::sscanf(line, "CapEff: %llx", &capabilities);
        std::fclose(status);
    }
    rlimit limit{};
    getrlimit(RLIMIT_MEMLOCK, &limit);
    return capabilities >> 14 & 1 || limit.rlim_cur == RLIM_INFINITY || g_locked + bytes <= limit.rlim_cur;
}
}  // namespace

extern "C" {
ibv_mr* ibv_reg_mr(ibv_pd* pd, void* address, size_t bytes, int access) {
    trace("reg_mr bytes=%zu access=%d", bytes, access);
    if (fails("reg_mr")) return nullptr;
    if (!may_lock(in_pages(address, bytes))) {
        trace("FAIL reg_mr: only %llu bytes are locked", (unsigned long long)g_locked);
        errno = ENOMEM;
        return nullptr;
    }
    g_locked += in_pages(address, bytes);
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    auto* region = new Region;
    region->pub = {pd->context, pd, address, bytes, 0, g_next_key, g_next_key};
    region->access = access;
    g_regions[g_next_key] = region;
    g_next_key += 0x11;
    reinterpret_cast<Domain*>(pd)->users++;
    return &region->pub;
}
int ibv_dereg_mr(ibv_mr* mr) {
    trace("dereg_mr bytes=%zu", mr->length);
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    reinterpret_cast<Domain*>(mr->pd)->users--;
    g_regions.erase(mr->rkey);
    g_locked -= in_pages(mr->addr, mr->length);
    delete reinterpret_cast<Region*>(mr);
    return 0;
}

ibv_comp_channel* ibv_create_comp_channel(ibv_context* context) {
    trace("create_comp_channel");
    if (fails("create_comp_channel")) return nullptr;
    int ends[2];
    if (pipe(ends) != 0) return nullptr;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    g_channels++;
    return new ibv_comp_channel{context, ends[0], ends[1]};
}
int ibv_destroy_comp_channel(ibv_comp_channel* channel) {
    trace("destroy_comp_channel");
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    g_channels--;
    close(channel->fd); close(channel->refcnt);
    delete channel;
    return 0;
}

ibv_cq* ibv_create_cq(ibv_context* context, int size, void* own, ibv_comp_channel* channel, int) {
    trace("create_cq size=%d channel=%d", size, channel != nullptr);
    if (fails("create_cq")) return nullptr;
    auto* cq = new Cq;
    cq->pub.context = context; cq->pub.channel = channel; cq->pub.cq_context = own; cq->pub.cqe = size;
    if (channel) cq->event_write = channel->refcnt;
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    g_cqs++;
    return &cq->pub;
}
int ibv_destroy_cq(ibv_cq* pub) {
    trace("destroy_cq");
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    for (Qp* qp : g_pairs) if (qp->pub.send_cq == pub || qp->pub.recv_cq == pub) {
        wrong("destroy_cq in use"); return EBUSY;
    }
    auto* cq = reinterpret_cast<Cq*>(pub);
    if (cq->events != 0) { wrong("destroy_cq with %d events that nobody took", cq->events); return EBUSY; }
    g_cqs--;
    delete cq;
    return 0;
}
int ibv_get_cq_event(ibv_comp_channel* channel, ibv_cq** cq, void** own) {
    uintptr_t which = 0;
    if (read(channel->fd, &which, sizeof which) != sizeof which) return -1;
    *cq = reinterpret_cast<ibv_cq*>(which);
    *own = (*cq)->cq_context;
    return 0;
}
void ibv_ack_cq_events(ibv_cq* pub, unsigned int count) {
    auto* cq = reinterpret_cast<Cq*>(pub);
    std::lock_guard<std::mutex> hold(cq->lock);
    cq->events -= int(count);
}

ibv_qp* ibv_create_qp(ibv_pd* pd, ibv_qp_init_attr* wanted) {
    trace("create_qp send=%u recv=%u pieces=%u,%u inline=%u all=%d", wanted->cap.max_send_wr, wanted->cap.max_recv_wr,
          wanted->cap.max_send_sge, wanted->cap.max_recv_sge, wanted->cap.max_inline_data, wanted->sq_sig_all);
    if (fails("create_qp")) return nullptr;
    if (wanted->qp_type != IBV_QPT_RC || !wanted->send_cq || !wanted->recv_cq) {
        wrong("create_qp of type %d", int(wanted->qp_type)); return nullptr;
    }
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    static unsigned next = 0;
    if (next >= kPairs) { wrong("too many queue pairs"); return nullptr; }
    auto* qp = new Qp;
    qp->index = next++;
    qp->cap = wanted->cap;
    if (qp->index == g_slow_pair) qp->slow_us = g_slow_us;
    qp->pub.context = pd->context; qp->pub.pd = pd; qp->pub.send_cq = wanted->send_cq;
        qp->pub.recv_cq = wanted->recv_cq;
    qp->pub.qp_num = kFirst + g_rank * kPairs + qp->index;
    qp->pub.qp_type = wanted->qp_type;
    pair_of(qp->pub.qp_num).device = reinterpret_cast<Context*>(pd->context)->device;
    reinterpret_cast<Domain*>(pd)->users++;
    g_pairs.push_back(qp);
    start_card();
    return &qp->pub;
}

int ibv_modify_qp(ibv_qp* pub, ibv_qp_attr* to, int mask) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    Qp* qp = reinterpret_cast<Qp*>(pub);
    std::lock_guard<std::mutex> own(qp->lock);
    trace("modify_qp pair=%u state=%d mask=%x mtu=%d dest=%u psn=%x,%x rd=%u,%u timer=%u access=%u "
          "port=%u,%u gid=%u hops=%u class=%u to=%u.%u time=%u tries=%u,%u",
          qp->index, int(to->qp_state), unsigned(mask), int(to->path_mtu),
              to->dest_qp_num ? (to->dest_qp_num - kFirst) : 0u, to->rq_psn, to->sq_psn,
          to->max_rd_atomic, to->max_dest_rd_atomic, to->min_rnr_timer, to->qp_access_flags, to->port_num,
              to->ah_attr.port_num,
          to->ah_attr.grh.sgid_index, to->ah_attr.grh.hop_limit, to->ah_attr.grh.traffic_class,
              to->ah_attr.grh.dgid.raw[13], to->ah_attr.grh.dgid.raw[15],
          to->timeout, to->retry_cnt, to->rnr_retry);
    if (fails("modify_qp")) return ENOMEM;
    Pair& mine = pair_of(pub->qp_num);
    const int init = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    const int rtr = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN
        | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    const int rts = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN
        | IBV_QP_MAX_QP_RD_ATOMIC;
    if (to->qp_state == IBV_QPS_INIT && pub->state == IBV_QPS_RESET && mask == init) {
        if (to->port_num != 1 || to->pkey_index != 0) return wrong("port %u", to->port_num);
    } else if (to->qp_state == IBV_QPS_RTR && pub->state == IBV_QPS_INIT && mask == rtr) {
        const uint32_t dest = to->dest_qp_num;
        if (g_cables) {
            // The driver asks who has the address, and waits for an answer that comes only through the right cable.
            const uint8_t* there = to->ah_attr.grh.dgid.raw;
            const unsigned rank = there[15] - 11u, lane = there[13] - 100u;
            const int here = wire_of(g_rank, mine.device);
            unsigned device = 0;
            while (device < kMostDevices && (device % 2 != lane || cable_of(rank, device) != there[14])) ++device;
            if (rank >= kRanks || device == kMostDevices || here < 0 || here != wire_of(rank, device)
                || mine.device % 2 != lane) {
                trace("no answer from %u.%u.%u.%u", there[12], there[13], there[14], there[15]);
                return ETIMEDOUT;
            }
            // `reach` in `mover-ring/src/cables.rs` only wants to know that.
            if (dest == 1) { pub->state = to->qp_state; mine.state = uint32_t(to->qp_state); return 0; }
        }
        if (dest < kFirst || dest >= kFirst + kRanks * kPairs || rank_of(dest) == g_rank)
            return wrong("no pair %u", dest);
        ibv_gid expected;
        gid_of(rank_of(dest), pair_of(dest).device, &expected);
        if (memcmp(expected.raw, to->ah_attr.grh.dgid.raw, 16) != 0) return wrong("pair %u has another address", dest);
        const unsigned own = mine.device, other = pair_of(dest).device;
        if (own % 2 != other % 2 || cable_of(g_rank, own) != cable_of(rank_of(dest), other))
            return wrong("nothing joins pair %u with this one", dest);
        if (!to->ah_attr.is_global || to->ah_attr.port_num != 1 || to->ah_attr.grh.sgid_index != gid_index(g_rank, own)
            || to->path_mtu < IBV_MTU_256 || to->path_mtu > IBV_MTU_4096)
            return wrong("a bad path");
        mine.dest = dest; mine.rq_psn = to->rq_psn;
    } else if (to->qp_state == IBV_QPS_RTS && pub->state == IBV_QPS_RTR && mask == rts) {
        mine.sq_psn = to->sq_psn;
    } else {
        return wrong("pair %u goes from state %d to %d with %x", qp->index, int(pub->state), int(to->qp_state),
            unsigned(mask));
    }
    pub->state = to->qp_state;
    mine.state.store(uint32_t(to->qp_state), std::memory_order_release);
    return 0;
}

int ibv_destroy_qp(ibv_qp* pub) {
    std::lock_guard<std::recursive_mutex> hold(g_lock);
    Qp* qp = reinterpret_cast<Qp*>(pub);
    trace("destroy_qp pair=%u", qp->index);
    pair_of(pub->qp_num).state.store(IBV_QPS_ERR, std::memory_order_release);
    pair_of(pub->qp_num).refused.store(IBV_WC_RETRY_EXC_ERR, std::memory_order_release);
    if (pair_of(pub->qp_num).dest != 0) pair_of(pair_of(pub->qp_num).dest).refused.store(IBV_WC_RETRY_EXC_ERR,
        std::memory_order_release);
    g_pairs.erase(std::find(g_pairs.begin(), g_pairs.end(), qp));
    reinterpret_cast<Domain*>(pub->pd)->users--;
    delete qp;
    return 0;
}

}
