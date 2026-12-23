// Compares `recall` with include/ds41_nvme_kv_tier.hpp.
//
//   bazel build //tests/recall_run
//   g++ -std=c++17 -O2 -pthread -I<ds41-fast>/include tests/recall_diff.cpp -o recall_diff
//   ./recall_diff 2000 1 bazel-bin/tests/recall_run/recall_run
//
// Hashes, the rows that are left, the index, the list of the payload's memory and what of it each range needs: both
// have to say the same. The records and prompts come from a few conversations with common starts, so that most of them
// match.
//
// The original's reader reads real records from a file, some of them damaged. Ours gets the same blocks in any order.
// Both have to give the same windows to the GPU in the same order, or refuse the record. Ours is watched too: nobody
// may write to a place that the GPU reads.
//
// The pacing and the choice of the slot aren't functions of their own in the C++. Here they are written once more, by
// hand.
//
// The C++ differs on purpose where two records are as good: it takes the one with the lower uid, and `recall` the one
// that was put first. So the records get their uids in order here, and come in order. Its payload has no limit, ours
// has one.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "ds41_nvme_kv_tier.hpp"

namespace kv = ds41::nvme_kv;
namespace pr = ds41::prefix_resume;
using Numbers = std::vector<uint64_t>;
constexpr size_t kMiB = kv::kBlockBytes;

[[noreturn]] static void fail(const std::string& what) {
    std::printf("DIFFERS: %s\n", what.c_str());
    std::exit(1);
}

static std::string text(const Numbers& all) {
    std::string s;
    for (size_t i = 0; i < std::min<size_t>(all.size(), 12); ++i) s += (i ? " " : "") + std::to_string(all[i]);
    return "[" + s + (all.size() > 12 ? " ..." : "") + "]";
}

struct Program {
    int in = -1, out = -1;
    pid_t pid = -1;

    explicit Program(const char* path) {
        int to[2], from[2];
        if (::pipe(to) || ::pipe(from)) fail("pipe");
        pid = ::fork();
        if (pid == 0) {
            ::dup2(to[0], 0);
            ::dup2(from[1], 1);
            for (int fd : {to[0], to[1], from[0], from[1]}) ::close(fd);
            ::execl(path, path, static_cast<char*>(nullptr));
            ::_exit(127);
        }
        ::close(to[0]);
        ::close(from[1]);
        in = to[1];
        out = from[0];
    }
    ~Program() {
        ::close(in);
        ::close(out);
        ::waitpid(pid, nullptr, 0);
    }
    void read(void* p, size_t n) {
        auto* to = static_cast<uint8_t*>(p);
        while (n) {
            const ssize_t got = ::read(out, to, n);
            if (got <= 0) fail("the program ended");
            to += got;
            n -= size_t(got);
        }
    }
    Numbers ask(uint64_t kind, const Numbers& rest) {
        Numbers all{rest.size() + 1, kind};
        all.insert(all.end(), rest.begin(), rest.end());
        const auto* p = reinterpret_cast<const uint8_t*>(all.data());
        for (size_t at = 0; at < 8 * all.size();) {
            const ssize_t n = ::write(in, p + at, 8 * all.size() - at);
            if (n <= 0) fail("the program doesn't listen");
            at += size_t(n);
        }
        uint64_t n = 0;
        read(&n, 8);
        Numbers answer(n);
        read(answer.data(), 8 * n);
        return answer;
    }
    void expect(const char* what, uint64_t kind, const Numbers& rest, const Numbers& theirs) {
        const Numbers ours = ask(kind, rest);
        if (ours == theirs) return;
        fail(std::string(what) + " of " + text(rest) + ": " + text(ours) + " and not " + text(theirs));
    }
};

static std::mt19937_64 rng;
static uint64_t below(uint64_t n) { return rng() % n; }
static Numbers joined(Numbers a, const Numbers& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Counts {
    long hashes = 0, rows = 0, better = 0, best = 0, hits = 0, lines = 0, covers = 0, covered = 0, paces = 0,
         waits = 0, lists = 0, copies = 0, picks = 0, picked = 0, records = 0, windows = 0, refused = 0,
         few = 0, halves = 0, others = 0;
} counts;

static uint64_t engine_chunk;
static pr::DispatchThresholds thresholds;
static Numbers an_engine() {
    static const int32_t chunks[] = {2688, 4096, 8192, 8192, 16384, 3072, 1024, 2560, 8000};
    engine_chunk = uint64_t(chunks[below(9)]);
    thresholds.sp_min_m = below(3) ? 640 : int32_t(256 + below(4000));
    thresholds.pp_min_m = below(3) ? 1025 : int32_t(1025 + below(4000));
    thresholds.kernel_min_m = below(3) ? 1025 : int32_t(1025 + below(6000));
    const auto& t = thresholds;
    return {engine_chunk, uint64_t(t.sp_min_m), uint64_t(t.pp_min_m), uint64_t(t.kernel_min_m)};
}

// ---- Hashes and the index ----

using Tokens = std::vector<int32_t>;
static Numbers numbers(const Tokens& t) {
    Numbers all;
    for (int32_t one : t) all.push_back(uint32_t(one));
    return all;
}

struct Talk {
    Tokens tokens;
    Numbers chain;
};
static std::vector<Talk> talks;

static void some_talks() {
    talks.clear();
    const size_t most = below(4) == 0 ? 60000 : 12000;
    for (int i = 0; i < 5; ++i) {
        Talk one;
        if (i > 0 && below(4)) {
            const Talk& from = talks[below(talks.size())];
            one.tokens.assign(from.tokens.begin(), from.tokens.begin() + long(below(from.tokens.size() + 1)));
        }
        const size_t len = one.tokens.size() + below(most);
        while (one.tokens.size() < len) one.tokens.push_back(int32_t(below(129280)));
        one.chain = kv::token_chain(one.tokens.data(), one.tokens.size());
        talks.push_back(std::move(one));
    }
}

static void check_hashes(Program& program) {
    Tokens t;
    const size_t n = below(700);
    for (size_t i = 0; i < n; ++i) t.push_back(int32_t(below(2) ? below(129280) : rng()));
    Numbers theirs = kv::token_chain(t.data(), t.size());
    const Numbers chain = theirs;
    for (size_t i = 0; i <= n; ++i) theirs.push_back(kv::prefix_hash(chain, t.data(), int32_t(i)));
    program.expect("the hashes", 0, numbers(t), theirs);
    counts.hashes += long(n);
}

// The tier asks `checkpoint_gate` without the few rows that a slot may compute with a full chunk's kernels, though the
// engine takes such a checkpoint when it admits the request. The port counts them. It also lets the first chunk share
// its rows with a whole one, as `resume` does.
static bool goes_on(int32_t at, int32_t prompt, const pr::Provenance& p) {
    const int32_t chunk = int32_t(engine_chunk);
    const auto gate = pr::checkpoint_gate(0, at, prompt, chunk, p, thresholds, true);
    if (gate.verdict != pr::CkptGate::kContinuationClass) return gate.allowed();
    const int32_t rows = prompt - at, both = chunk + (rows - 1) % chunk + 1;
    return rows >= chunk && pr::continuation_chunks_in_class(rows, both - both / 2, chunk,
                                                             pr::dispatch_class(chunk, thresholds), thresholds);
}
static int32_t rows_of(int32_t prompt, int32_t shared, int32_t held, int32_t checkpoint, bool counts_it,
                       const pr::Provenance& p) {
    const std::pair<int32_t, int32_t> ck{0, checkpoint};
    const int32_t rows = kv::rows_left(pr::kLevelCone, prompt, shared, held, &ck, counts_it, int32_t(engine_chunk), p,
                                       thresholds);
    if (!counts_it || prompt - checkpoint >= rows || !goes_on(checkpoint, prompt, p)) return rows;
    ++(prompt - checkpoint <= 1024 ? counts.few : counts.halves);
    return prompt - checkpoint;
}

static void check_rows(Program& program) {
    const Numbers engine = an_engine();
    for (int i = 0; i < 20; ++i) {
        const uint64_t chunk = engine_chunk;
        auto place = [&](uint64_t most) {
            const uint64_t p = below(most + 1);
            return below(2) ? p / chunk * chunk : below(2) ? p / 128 * 128 : p;
        };
        const uint64_t held = 1 + place(8 * chunk), shared = below(3) ? place(held) : held + below(300);
        uint64_t prompt = below(4) ? std::min(shared, held) + below(3 * chunk) + 1 : 1 + place(8 * chunk);
        const uint64_t checkpoint = below(3) ? place(std::min(prompt, held)) : 0, known = below(3) ? place(held) : held;
        if (checkpoint && below(4) == 0) prompt = checkpoint + below(1100);
        pr::Provenance p;
        p.relaxed_end = int32_t(known);
        // As in `Index::best`, a checkpoint counts only if it isn't at 0 and isn't after the prompt.
        const int32_t rows = rows_of(int32_t(prompt), int32_t(shared), int32_t(held), int32_t(checkpoint),
                                     checkpoint > 0 && checkpoint <= prompt, p);
        program.expect("the rows left", 1, joined(engine, {prompt, shared, held, checkpoint, known}), {uint64_t(rows)});
        const uint64_t slot = place(held);
        const int32_t stored = kv::stored_len(p, int32_t(checkpoint), int32_t(slot));
        program.expect("the length stored", 17, {known, checkpoint, slot}, {uint64_t(stored)});
        ++counts.rows;
        counts.better += uint64_t(rows) < prompt;
    }
}

struct Donor {
    kv::RecordMeta m;
    Numbers chain;
};
static Donor a_donor(uint64_t uid) {
    const Talk& talk = talks[below(talks.size())];
    Donor d;
    d.m.uid = uid;
    d.m.namespace_id = 7 + (below(12) == 0);
    d.m.len = int32_t(1 + below(talk.tokens.size() + 1));
    if (size_t(d.m.len) > talk.tokens.size()) d.m.len = int32_t(talk.tokens.size());
    const int32_t step = below(2) ? int32_t(engine_chunk) : 128;
    d.m.ckpt_len = below(3) ? int32_t(below(uint64_t(d.m.len) + 1)) / step * step : d.m.len;
    d.m.relaxed_end = below(3) ? d.m.len : int32_t(below(uint64_t(d.m.len) + 1));
    d.m.ckpt_hash = below(30) ? kv::prefix_hash(talk.chain, talk.tokens.data(), d.m.ckpt_len) : rng();
    d.chain = Numbers(talk.chain.begin(), talk.chain.begin() + d.m.len / 128);
    return d;
}
static Numbers of_donor(const Donor& d) {
    const uint64_t len = uint64_t(d.m.len), checkpoint = uint64_t(d.m.ckpt_len), known = uint64_t(d.m.relaxed_end);
    return joined({d.m.uid, d.m.namespace_id, len, checkpoint, d.m.ckpt_hash, known}, d.chain);
}

// `Index::best` with the rows as above.
static kv::Index::Best best_of(const std::map<uint64_t, Donor>& all, const Talk& prompt) {
    kv::Index::Best b;
    b.rows = int32_t(prompt.tokens.size());
    for (const auto& [uid, one] : all) {
        const kv::RecordMeta& m = one.m;
        const int32_t lcp = kv::chain_lcp(one.chain, prompt.chain);
        if (m.namespace_id != 7 || lcp <= 0) continue;
        const bool counts_it = m.ckpt_len > 0 && size_t(m.ckpt_len) <= prompt.tokens.size() &&
                               lcp >= m.ckpt_len / 128 * 128 &&
                               kv::prefix_hash(prompt.chain, prompt.tokens.data(), m.ckpt_len) == m.ckpt_hash;
        const int32_t rows = rows_of(int32_t(prompt.tokens.size()), lcp, m.len, m.ckpt_len, counts_it,
                                     kv::provenance_of(m));
        if (rows < b.rows || (b.uid != 0 && rows == b.rows && m.len < b.len)) b = {uid, rows, m.len};
    }
    return b;
}

static void check_index(Program& program) {
    some_talks();
    const Numbers engine = an_engine();
    kv::Index theirs;
    std::map<uint64_t, Donor> all;
    program.ask(5, {});
    uint64_t uid = 0;
    for (int i = 0; i < 60; ++i) {
        const uint64_t what = below(10);
        if (what < 3) {
            const Donor d = a_donor(++uid);
            if (d.m.len == 0) continue;
            theirs.put(d.m, d.chain);
            all[d.m.uid] = d;
            program.expect("a put", 2, of_donor(d), {});
        } else if (what == 3 && uid) {
            const uint64_t one = 1 + below(uid);
            theirs.erase(one);
            all.erase(one);
            program.expect("an erase", 3, {one}, {});
        } else if (what == 4 && below(3) == 0) {
            Numbers left;
            for (uint64_t one = 1; one <= uid; ++one) if (below(4)) left.push_back(one);
            theirs.retain(left);
            for (auto it = all.begin(); it != all.end();) {
                it = std::binary_search(left.begin(), left.end(), it->first) ? std::next(it) : all.erase(it);
            }
            std::shuffle(left.begin(), left.end(), rng);
            program.expect("a retain", 4, left, {});
        } else if (what < 7) {
            Talk prompt = talks[below(talks.size())];
            prompt.tokens.resize(below(3) ? prompt.tokens.size() : below(prompt.tokens.size() + 1));
            for (uint64_t more = below(2) * below(3000); more; --more) prompt.tokens.push_back(int32_t(below(129280)));
            prompt.chain = kv::token_chain(prompt.tokens.data(), prompt.tokens.size());
            const long on_purpose = counts.few + counts.halves;
            const auto best = best_of(all, prompt);
            const auto old = theirs.best(prompt.tokens.data(), int32_t(prompt.tokens.size()), prompt.chain, 7,
                                         pr::kLevelCone, int32_t(engine_chunk), thresholds);
            const bool same = old.uid == best.uid && old.rows == best.rows && old.len == best.len;
            if (!same && counts.few + counts.halves == on_purpose) fail("the copy of `Index::best` differs");
            counts.others += !same;
            program.expect("the best record", 6, joined(joined(engine, {7}), numbers(prompt.tokens)),
                           best.uid ? Numbers{best.uid, uint64_t(best.rows), uint64_t(best.len)} : Numbers{});
            ++counts.best;
            counts.hits += best.uid != 0;
        } else {
            const Donor d = a_donor(1000);
            const Numbers line = theirs.same_line(d.chain, d.m.len, 7);
            program.expect("a line", 7, joined({uint64_t(d.m.len), 7}, d.chain), line);
            const bool covers = theirs.covers(d.chain, d.m.len, d.m.relaxed_end, d.m.ckpt_len, d.m.namespace_id);
            const Numbers covered = theirs.covered_by(d.chain, d.m.len, d.m.relaxed_end, d.m.namespace_id, 4);
            program.expect("what covers", 8, of_donor(d), joined({uint64_t(covers)}, covered));
            counts.lines += !line.empty();
            counts.covers += covers;
            counts.covered += !covered.empty();
        }
    }
}

// ---- The payload ----

static void check_payload(Program& program) {
    // The memory is a range of numbers. Nobody reads it.
    kv::SegmentList list;
    Numbers rest{0};
    uint64_t at = 1 + below(1u << 20);
    const uint64_t pieces = below(40);
    for (uint64_t i = 0; i < pieces; ++i) {
        const uint64_t bytes = below(6) == 0 ? 0 : 1 + below(below(2) ? 100 : 3 * kMiB);
        const bool gpu = below(3) != 0;
        if (below(3) == 0) at += 1 + below(1u << 24);
        list.add(reinterpret_cast<void*>(at), bytes, gpu);
        rest.insert(rest.end(), {at, bytes, gpu});
        ++rest[0];
        at += bytes;
    }
    Numbers theirs{list.bytes()};
    for (int i = 0; i < 12; ++i) {
        const uint64_t off = i < 8 ? uint64_t(i) * kMiB : below(list.bytes() + 100), n = i < 8 ? kMiB : below(3 * kMiB);
        rest.insert(rest.end(), {off, n});
        list.for_range(off, n, [&](uint8_t* p, size_t to, size_t bytes, bool device) {
            theirs.insert(theirs.end(), {reinterpret_cast<uint64_t>(p), to, bytes, device});
            ++counts.copies;
            return true;
        });
    }
    program.expect("the copies", 10, rest, theirs);
    ++counts.lists;
}

// ---- Pacing, and which slot is next. Copied by hand from `Writer::pace` and `nvme_kv_spill_one`. ----

static void check_pace(Program& program) {
    uint64_t due = below(2) ? 0 : 1000000000 + below(1000000000), now = 1000000000 + below(1000000000);
    const double mbps = 1 + double(below(100000)), busy_mbps = below(3) ? double(below(500)) : 0;
    for (int i = 0; i < 30; ++i) {
        const uint64_t left = 1 + below(kMiB), last = below(2) ? now - std::min(now, below(400000000)) : now;
        const bool paused = below(8) == 0, fast = below(8) == 0;
        const Numbers ours =
            program.ask(9, {due, now, left, uint64_t(mbps * 1e6), uint64_t(busy_mbps * 1e6), last, paused, fast});
        const bool busy = now - last < 200000000, hold = paused || (busy && !fast && busy_mbps <= 0);
        Numbers theirs;
        if (!hold && (fast || now >= due)) {
            const uint64_t n = std::min<uint64_t>(left, busy && !fast ? 128u << 10 : kMiB);
            const double speed = std::max(0.001, busy ? busy_mbps : mbps);
            due = fast ? now : std::max(due, now - 5000000) + uint64_t(double(n) / speed * 1e3);
            theirs = {1, n, due};
        } else {
            theirs = {0, hold ? now + 20000000 : std::min(due, now + 100000000), due};
            ++counts.waits;
        }
        // The C++ rounds the time down, and ours is rounded up.
        if (ours.size() != 3 || ours[0] != theirs[0] || ours[1] != theirs[1] || ours[2] < theirs[2] ||
            ours[2] > theirs[2] + 1) {
            fail("the pace: " + text(ours) + " and not " + text(theirs));
        }
        due = ours[2];
        now += below(3) ? below(20000000) : below(300000000);
        ++counts.paces;
    }
}

static void check_slots(Program& program) {
    struct Seen { uint64_t serial = 0, lru = 0; int64_t since = 0; bool done = false; };
    struct Parked { bool is = false; uint64_t serial = 0, lru = 0; };
    const size_t slots = 1 + below(16);
    std::vector<Seen> seen(slots);
    std::vector<Parked> parked(slots);
    program.ask(12, {});
    uint64_t now = 1 + below(1000), serial = 0, tick = 0;
    const uint64_t delay = below(3000);
    for (int i = 0; i < 80; ++i) {
        now += below(400);
        for (auto& p : parked) {
            if (below(6)) continue;
            if (!p.is) p = {true, ++serial, ++tick};
            else if (below(2)) p.is = false;
            else p.lru = ++tick;
        }
        int pick = -1;
        for (size_t s = 0; s < slots; ++s) {
            auto& one = seen[s];
            const Parked& p = parked[s];
            if (!p.is) { one = Seen{}; continue; }
            if (p.serial != one.serial) one = {p.serial, p.lru, int64_t(now), false};
            else if (p.lru != one.lru) { one.lru = p.lru; one.since = int64_t(now); }
            if (one.done || int64_t(now) - one.since < int64_t(delay)) continue;
            if (pick < 0 || one.since < seen[size_t(pick)].since) pick = int(s);
        }
        if (pick >= 0) seen[size_t(pick)].done = true;
        Numbers rest{now, delay, slots};
        for (const auto& p : parked) rest.insert(rest.end(), {p.is, p.serial, p.lru});
        program.expect("the slot to store", 11, rest, pick >= 0 ? Numbers{uint64_t(pick)} : Numbers{});
        ++counts.picks;
        counts.picked += pick >= 0;
    }
}

// ---- Reading a record ----

static void check_reader(Program& program, const std::string& dir) {
    kv::StoreConfig cfg;
    cfg.dir = dir;
    cfg.file_bytes = kv::kDataOffset + 80 * kMiB;
    cfg.min_free_bytes = 0;
    kv::Digest identity{};
    auto store = std::make_shared<kv::Store>();
    std::string err, fresh;
    if (!store->open(cfg, identity, &err, &fresh)) fail("the C++ can't open its file: " + err);
    auto* places = static_cast<uint8_t*>(std::aligned_alloc(4096, kv::Reader::kStagingBytes));
    auto* block = static_cast<uint8_t*>(std::aligned_alloc(4096, kMiB));
    kv::Reader reader;
    reader.start(store, places, 4);
    for (int round = 0; round < 12; ++round) {
        // A record whose blocks have their index in each word.
        const uint32_t n = round == 0 ? 1 : round == 1 ? 32 : round == 2 ? 33 : uint32_t(1 + below(70));
        kv::Record r;
        r.m.n_blocks = n;
        r.m.payload_bytes = uint64_t(n) * kMiB - below(kMiB);
        const long damaged = below(3) == 0 ? long(below(n)) : -1;
        std::vector<uint32_t> all(80);
        for (uint32_t i = 0; i < 80; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (uint32_t i = 0; i < n; ++i) {
            std::fill_n(reinterpret_cast<uint32_t*>(block), kMiB / 4, i + 1);
            r.blocks.push_back(all[i]);
            r.crc.push_back(kv::block_crc(block));
            if (long(i) == damaged) block[below(kMiB)] ^= 1;
            if (!store->write_piece(all[i], 0, block, kMiB)) fail("the C++ can't write");
        }
        Numbers theirs;
        const bool fine = reader.read(
            r, kv::Clock::now() + std::chrono::seconds(60),
            [&](int half, uint64_t off, size_t bytes, const uint8_t* p) {
                for (size_t at = 0; at < bytes; at += kMiB) {
                    const uint32_t first = *reinterpret_cast<const uint32_t*>(p + at);
                    if (first != (off + at) / kMiB + 1) fail("the C++ copies another block");
                }
                theirs.insert(theirs.end(), {uint64_t(half), off / kMiB, (bytes + kMiB - 1) / kMiB});
                return true;
            },
            [](int) { return true; }, &err);
        if (fine != (damaged < 0)) fail("the C++ reads a damaged record");

        // Ours, with a disk and a GPU that end their work in any order.
        std::vector<long> has(32, -1);      // the block in each place, or -2 while the disk writes to it
        std::vector<std::pair<uint64_t, uint64_t>> asked;
        std::optional<std::array<uint64_t, 3>> copying[2];
        Numbers ours;
        program.ask(13, {n});
        bool done = false, stopped = false;
        while (!done && !stopped) {
            const Numbers act = program.ask(14, {0});
            if (act.at(0) == 1) {
                if (copying[act[2] / 16]) fail("a read to a half that the GPU copies");
                if (has.at(act[2]) == -2) fail("two reads to a place");
                has[act[2]] = -2;
                asked.push_back({act[1], act[2]});
            } else if (act[0] == 2) {
                if (copying[act.at(1)]) fail("two copies of a half");
                for (uint64_t i = 0; i < act[3]; ++i) {
                    if (has.at(act[1] * 16 + i) != long(act[2] + i)) fail("a copy of another block");
                }
                copying[act[1]] = {act[1], act[2], act[3]};
                ours.insert(ours.end(), act.begin() + 1, act.end());
            } else if (act[0] == 3) {
                const bool copy = copying[0] || copying[1];
                if (asked.empty() && !copy) fail("it waits for nothing");
                if (!asked.empty() && (!copy || below(3))) {
                    const size_t pick = below(2) ? 0 : below(asked.size());
                    const auto [index, place] = asked[pick];
                    asked.erase(asked.begin() + long(pick));
                    const bool right = long(index) != damaged;
                    has[place] = right ? long(index) : -1;
                    program.ask(15, {place, right ? 0u : 2u});
                } else {
                    const uint64_t half = copying[0] && (!copying[1] || below(2)) ? 0 : 1;
                    copying[half].reset();
                    program.ask(16, {half, 1});
                }
            } else if (act[0] == 4) {
                done = true;
            } else {
                if (act.at(1) != 2) fail("another reason to stop");
                stopped = true;
            }
        }
        if (done != fine) fail("one of the two refuses the record");
        if (done && ours != theirs) fail("the windows " + text(ours) + " and not " + text(theirs));
        ++counts.records;
        counts.windows += long(ours.size() / 3);
        counts.refused += stopped;
    }
    reader.stop();
    store->close();
    std::free(places);
    std::free(block);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::printf("recall_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Program program(argv[3]);
    char dir[] = "/dev/shm/recall_diff.XXXXXX";
    if (!::mkdtemp(dir)) fail("mkdtemp");
    for (long i = 0; i < rounds; ++i) {
        check_hashes(program);
        check_rows(program);
        if (i % 8 == 0) check_index(program);
        check_payload(program);
        check_pace(program);
        check_slots(program);
        if (i % 100 == 0) check_reader(program, dir);
    }
    [[maybe_unused]] const int gone = std::system(("rm -rf " + std::string(dir)).c_str());
    const Counts& c = counts;
    std::printf("all the same: %ld hashes; %ld prompts with one donor, %ld of them with fewer rows; %ld searches, "
                "%ld found a record; %ld lines, %ld covered, %ld cover others\n",
                c.hashes, c.rows, c.better, c.best, c.hits, c.lines, c.covers, c.covered);
    std::printf("%ld payloads with %ld copies; %ld steps of the pacing, %ld of them wait; %ld looks at the slots, "
                "%ld chose one; %ld records read in %ld windows, %ld refused\n",
                c.lists, c.copies, c.paces, c.waits, c.picks, c.picked, c.records, c.windows, c.refused);
    std::printf("on purpose: %ld times few rows after a checkpoint, %ld times two chunks that share their rows, and "
                "%ld searches with another answer for it\n",
                c.few, c.halves, c.others);
}
