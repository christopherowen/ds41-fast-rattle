// Compares `begin` with what `ds41_engine_submit_internal` chooses, and plays the mover and the GPU for it.
//
//   tests/begin_parts.sh <ds41-fast> parts && bazel build //tests/begin_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include -Iparts tests/begin_diff.cpp -o begin_diff
//   ./begin_diff 2000 1 bazel-bin/tests/begin_run/begin_run
//
// The C++ that chooses is the original's, copied as it is, with an engine around it that has just the fields that it
// reads. The program says which slots there are, and this side does with its own notes what the original does then. It
// notes what is known of a slot's entries, its checkpoint, and when a parked slot was of use. For each request the
// whole list of choices is compared, and after each step what both remember of each slot.
//
// Apart from that it plays a mover with real tokens. Each slot has the tokens that its state is for, and an entry for
// each of them: the hash of all tokens up to it, and whether a kernel of a full chunk wrote it. So it sees a checkpoint
// that isn't of the text, a number that is used or forgotten twice, a pass that doesn't begin where the state is, and
// an entry that another kernel wrote than for a prompt that reuses nothing.
//
// These differences are meant, and counted:
// - Where the C++ finds no first chunk after a checkpoint because it divides all rows by the count of chunks, or finds
//   another one than `resume`, that of `resume` counts.
// - A first chunk that has no new row after the rows that run again gets a page of them, or there is no such choice.
// - There is one checkpoint for each slot, and none with rows of answers.
// - A request that waited begins again as a new one would.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <random>
#include <set>
#include <signal.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "ds41_prefix_image.hpp"
#include "ds41_prefix_limits.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"
// Since v0.19.0. A part of a prompt that is there may be left alone if it costs another pass over the experts, but only
// where these come from a disk. And requests of the engine itself can prepare what several prompts have in common, but
// only with one Spark or two. So neither does anything here.
#if __has_include("ds41_prefix_split.hpp")
#include "ds41_prefix_split.hpp"
#include "ds41_reuse_cost.hpp"
#define SINCE_19 1
#endif

namespace pr = ds41::prefix_resume;
using u32 = uint32_t;
using u64 = uint64_t;
using List = std::vector<u32>;
using Tokens = std::vector<int32_t>;

// ---- What the original's code reads

struct FakePool {
    const Tokens *held = nullptr;
    std::vector<bool> armed;
    int32_t slot_seq_len(int32_t slot) const { return held[slot].size(); }
    bool resume_redirect_armed(int32_t slot) const { return armed[slot]; }
    bool pages_shared_from(int32_t, int32_t) const { return false; }
};
struct FakeRuntime {
    FakePool pool;
    pr::DispatchThresholds limits;
    const FakePool &kv_pool() const { return pool; }
    bool is_initialized() const { return true; }
    bool slot_state_faulted(int32_t) const { return false; }
    // Vectors that steer the model aren't ported.
    pr::DispatchThresholds prefix_resume_dispatch_thresholds_for_glp(bool) const { return limits; }
    bool glp_active() const { return false; }
};
struct FakeCheckpoint {
    bool resident_in_place = false;
    int32_t seq_len = 0;
    bool valid() const { return seq_len > 0; }
};
struct FakeSlice {
    struct Part { int rows = 0; };
    u64 request_id = 0;
    bool active() const { return false; }
    int rows() const { return 0; }
    const Part *suspended_part(u64) const { return nullptr; }
};
struct ActiveReq {
    int32_t slot_id = -1;
    u64 admit_serial = 0, cache_ns_id = 0, cache_salt_id = 0;
    Tokens prompt;     // where all rows of all pictures have the same token
    int32_t prefill_done = 0, resume_first_chunk = 0;
    bool resume_force_class = false, cancelled = false, vision_no_park = false, resume_no_park = false;
    bool live_donor_refused = false;
    pr::InflightHold inflight_hold;
    bool faulted() const { return false; }
    // From here on it's ours.
    u64 id = 0;
    Tokens text;       // the prompt and the answer, where each row of a picture is told apart
    ds41::prefix_image::Marks marks;
    u32 made = 0, most = 0, stop = 0;
    bool has_stop = false;
    ds41::ParkedSlotPrefixManager::ShareLink share_link;
    int32_t again = 0; // where the rows begin that run again before the first chunk
    int32_t taken = 0; // meanwhile, the entries that it has from another slot
    bool reused = false, usual = true;
};
struct FakeStats {
    u64 gate_redirects = 0, gate_not_prompt_end = 0, gate_provenance = 0, gate_small_continuation = 0;
    u64 gate_cold_final_chunk = 0;
};
struct ds41_engine_t {
    bool use_tp4_runtime = true, prefix_park_enabled = true, batch_invariant_exact = true, l20_ckpt_enabled = false;
    bool prefix_micro_cont_enabled = true, prefix_share_enabled = true, prefix_inflight_share_enabled = true;
    bool prefix_split_enabled = false;
    int prefix_resume_level = 2;
    int32_t max_prefill_chunk = 8192;
    u64 cache_namespace_id = 0;
    FakeRuntime tp4_runtime;
    FakeSlice slice;
    FakeStats prefix_stats;
    ds41::ParkedSlotPrefixManager parked_mgr;
    std::vector<pr::Provenance> slot_resume_prov;
    std::vector<Tokens> slot_history;
    std::vector<ds41::prefix_image::Marks> slot_images;
    std::vector<std::array<FakeCheckpoint, 2>> slot_checkpoints;
    std::unordered_map<u64, ActiveReq> reqs;
};
enum { DS41_ERR_INTERNAL = 1 };
static bool flush_pending_async_checkpoint_locked(ds41_engine_t *) { return true; }
static pr::Plan plan_l20_resume_locked(ds41_engine_t *, const int32_t *, size_t, u64, bool, u64, int32_t, int32_t *) {
    return {};
}

#include "begin_functions.inc"

#ifdef SINCE_19
struct FakeOptions {};
static bool grammar_follows(const FakeOptions &) { return false; }
// Every rank has its experts in memory.
static ds41::reuse_cost::Passes expert_passes_locked(const ds41_engine_t *) { return {}; }
static bool reuse_pays(u64, int32_t prompt, const char *, int32_t start, int32_t first,
                       const ds41::reuse_cost::Passes &passes, int64_t margin) {
    return ds41::reuse_cost::pays(prompt, start, first, passes, margin);
}
static std::vector<ds41::prefix_split::Leader> split_leaders_locked(const ds41_engine_t *, u64, u64) { return {}; }
static bool split_short_only_locked(const ds41_engine_t *) { return false; }
static pr::InflightChoice split_hold_choice(const ds41::prefix_split::Leader &) { return {}; }
#endif

// ---- The differences that are meant

static long small_chunks = 0, other_first = 0, more_first = 0, shorter = 0, dropped = 0;

static bool same_class(int32_t rows, int32_t chunk, const pr::DispatchThresholds &limits) {
    return pr::dispatch_class(rows, limits) == pr::dispatch_class(chunk, limits);
}

namespace ds41::prefix_image {
static pr::CkptGateResult our_gate(int32_t id, int32_t hit, int32_t prompt, int32_t chunk, const pr::Provenance &known,
                                   const pr::DispatchThresholds &limits, const Marks &marks, bool micro) {
    auto r = checkpoint_gate(id, hit, prompt, chunk, known, limits, marks, micro);
    if (!marks.empty() && hit < prompt) {
        // Here a chunk only shares its rows with the rest, and not with all others: `tests/prefix_diff.cpp`.
        if (!r.allowed() && r.verdict != pr::CkptGate::kContinuationClass) return r;
        const int32_t rows = prompt - hit, rest = rows - (rows - 1) / chunk * chunk, both = chunk + rest;
        int32_t first = 0;
        for (int32_t one : {rest, rows < chunk ? rest : both - both / 2, std::min(rows, chunk - hit % chunk)}) {
            if (first == 0 && pr::continuation_chunks_in_class(rows, one, chunk, pr::dispatch_class(chunk, limits), limits)
                && continuation_uniform(marks, hit, prompt, one, chunk)) first = one;
        }
        other_first += r.allowed() && first && first != r.first_chunk;
        more_first += first && !r.allowed();
        if (r.allowed() && !first) { printf("the C++ goes on from a checkpoint, and here nobody would\n"); exit(1); }
        if (first) r.verdict = pr::CkptGate::kAllow;
        r.first_chunk = first;
        return r;
    }
    // The C++ doesn't look at any checkpoint if its chunks have 1024 rows or fewer.
    if (chunk <= 1024 && hit == prompt && id == 0) ++small_chunks, r.verdict = pr::CkptGate::kAllow;
    if (hit >= prompt || prompt - hit <= 1024) return r;
    if (!r.allowed() && r.verdict != pr::CkptGate::kContinuationClass) return r;
    const int32_t rows = prompt - hit, rest = rows - (rows - 1) / chunk * chunk, both = chunk + rest;
    auto is_long = [&](int32_t n) { return n > 1024 && same_class(n, chunk, limits); };
    int32_t first = 0;
    if (is_long(rest)) first = rest;
    else if (rows >= chunk && is_long(both / 2)) first = both - both / 2;
    if (r.allowed()) {
        if (first == 0) { printf("the C++ goes on from a checkpoint, and resume wouldn't\n"); exit(1); }
        other_first += first != r.first_chunk;
    } else if (first) {
        ++more_first;
        r.verdict = pr::CkptGate::kAllow;
    }
    r.first_chunk = first;
    return r;
}
}

// A way to begin: 0 waits, 1 runs rows again, 2 shares a checkpoint, 3 adopts its slot.
struct Way {
    u32 kind, slot, a, b, c;
    bool operator==(const Way &o) const { return kind == o.kind && slot == o.slot && a == o.a && b == o.b && c == o.c; }
};

// The original's choices, one after the other, as if each of them couldn't be had.
static int original(ds41_engine_t *engine, const Tokens &prompt, const ds41::prefix_image::Marks &img_marks, u64 req_salt_id, const List &limits,
                    std::vector<Way> &ways, int &whole) {
    const u64 req_ns_id = engine->cache_namespace_id;
    const bool req_glp_active = false;
    const int32_t *prompt_tokens = prompt.data();
    const size_t prompt_len = prompt.size();
    const bool prefix_ok = true;
    // No request has a fault that waits to be cleared.
    const bool reuse_ok = prefix_ok;
#ifdef SINCE_19
    const bool has_vision = !img_marks.empty();
    const FakeOptions opts;
#endif
    struct { u64 request_id = 0; } request, *params = &request;
    auto image_reuse_cap = [&](int32_t slot, int32_t common) {
        const int64_t limit = (size_t)slot < limits.size() ? limits[slot] : 0;
        const ds41::prefix_image::Marks none, &theirs = (size_t)slot < engine->slot_images.size() ? engine->slot_images[slot]
            : none;
        const int32_t most = (int32_t)std::min<int64_t>(common, limit);
        auto cap = ds41::prefix_image::reuse_cap(theirs, img_marks, most, pr::long_lane_chunk(engine->max_prefill_chunk),
            true);
        if (cap.cap < common && cap.reason == ds41::prefix_image::Cap::kNone) cap.reason = ds41::prefix_image::Cap::kImage;
        return cap;
    };
#define checkpoint_gate our_gate
#include "begin_choice.inc"
#undef checkpoint_gate
    whole = park_match.found && park_match.exact_full_prompt ? park_match.slot_id : -1;
    while (true) {
        if (inflight_hold) {
            // The C++ waits for the next chunk of the other one in any case. `turn` waits until it has so many entries,
            // and before it runs rows again it has some more than the C++ counts.
            const ActiveReq &lead = engine->reqs[inflight.request_id];
            const int32_t until = lead.again ? std::max(inflight.plan.keep_len, lead.taken + 1)
                : inflight.plan.keep_len;
            ways.push_back({0, (u32)inflight.slot_id, (u32)inflight.request_id, (u32)until, 0});
            abandon_resume();
            continue;
        }
        if (resume_plan.found) {
            u32 from = resume_plan.replay_start, kept = resume_plan.keep_len, first = resume_plan.first_chunk;
            const u32 to = from + first;
            bool there = true;
            if (kept >= to) {
                if (kept != to || kept < 128) there = false;
                else if (first >= 2688) kept -= 128;
                else if (from >= 256) from -= 128, kept -= 128;
                else there = false;
                ++(there ? shorter : dropped);
            }
            if (there) ways.push_back({1, (u32)resume_donor, from, kept, to - kept});
            abandon_resume();
            continue;
        }
        if (share_plan) {
            ways.push_back({2, (u32)park_match.slot_id, (u32)park_match.hit_len, (u32)park_gate.first_chunk,
                            park_gate.force_prefill_class});
            share_plan = false;
            drop_unsafe_consuming();
        }
        if (park_match.found) {
            ways.push_back({3, (u32)park_match.slot_id, (u32)park_match.hit_len, (u32)park_gate.first_chunk,
                            park_gate.force_prefill_class});
        }
        return 0;
    }
}

// ---- The program

struct Program {
    int to, from;
    explicit Program(const char *path) {
        int in[2], out[2];
        if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC)) exit(2);
        if (fork() == 0) {
            dup2(in[0], 0); dup2(out[1], 1);
            execl(path, path, (char *)nullptr);
            _exit(127);
        }
        close(in[0]); close(out[1]);
        to = in[1]; from = out[0];
    }
    void all(bool out, void *data, size_t size) {
        char *p = (char *)data;
        while (size) {
            ssize_t n = out ? write(to, p, size) : read(from, p, size);
            if (n <= 0) {
                int status = 0;
                wait(&status);
                printf("the program ended with %d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
                exit(1);
            }
            p += n; size -= n;
        }
    }
    List ask(const List &message) {
        u32 count = message.size();
        all(true, &count, 4);
        all(true, (void *)message.data(), 4 * (size_t)count);
        all(false, &count, 4);
        List answer(count);
        all(false, answer.data(), 4 * (size_t)count);
        return answer;
    }
};
static void put(List &message, const Tokens &list) {
    message.push_back(list.size());
    message.insert(message.end(), list.begin(), list.end());
}
struct Reader {
    const List &all;
    size_t at = 0;
    u32 one() { if (at >= all.size()) { printf("a short answer\n"); exit(1); } return all[at++]; }
    List list() {
        List some;
        for (u32 left = one(); left > 0; --left) some.push_back(one());
        return some;
    }
};

// ---- The mover and the pages

static u64 mix(u64 a, u64 b) {
    u64 x = (a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2))) * 0xff51afd7ed558ccdull;
    x = (x ^ (x >> 33)) * 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 29);
}
struct Entry { u64 hash; bool full, shown; };

// ---- Pictures

// Row 7 of picture 3 is the token 10000 + 3 * 1024 + 7 here. Those that read it only see the token 1023.
static const int32_t kFirst = 10000, kRows = 1024, kBlind = 1023;
struct Shot { int32_t rows; u32 high, wide; };
static int32_t blind(int32_t token) { return token >= kFirst ? kBlind : token; }
static Tokens blind(Tokens text) { for (int32_t &token : text) token = blind(token); return text; }
// The pictures of a prompt. Where one isn't whole any more, there are other tokens then.
static ds41::prefix_image::Marks marks_in(Tokens &text, const std::vector<Shot> &shots) {
    ds41::prefix_image::Marks marks;
    for (size_t at = 0; at < text.size();) {
        if (text[at] < kFirst) { ++at; continue; }
        const int32_t which = (text[at] - kFirst) / kRows, first = kFirst + which * kRows;
        int32_t rows = 0;
        while (at + rows < text.size() && text[at + rows] == first + rows && rows < shots[which].rows) ++rows;
        if (rows < shots[which].rows) { text[at] = text[at] % 1000; ++at; continue; }
        ds41::prefix_image::ImageMark one{(int32_t)at, rows, shots[which].high, shots[which].wide, {}};
        one.id[0] = which + 1;
        marks.push_back(one);
        at += rows;
    }
    return marks;
}
static void put(List &message, const ds41::prefix_image::Marks &marks) {
    message.push_back(marks.size());
    for (const auto &one : marks) message.insert(message.end(), {(u32)one.start, (u32)one.len, one.n_vit_h, one.n_vit_w,
        (u32)one.id[0]});
}
struct Past { u32 held, runs, salt, known, kept, again, until, as_full, reads, waits; };

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    signal(SIGPIPE, SIG_IGN);
    setenv("DS41_PREFIX_CLASS_MIN_M", "0", 1);
    const long count = atol(argv[1]);
    std::mt19937_64 random(strtoull(argv[2], nullptr, 10));
    auto below = [&](u64 n) { return (u32)(random() % n); };
    Program program(argv[3]);

    static const int32_t chunks[] = {2688, 3072, 4096, 4096, 8192, 1024};
    // Some have long conversations, and room for them.
    const bool talks = below(4) == 0;
    const u32 slots = talks ? 4 + below(5) : 1 + below(8), chunk = chunks[below(6)],
        capacity = talks ? 24000 * slots : 9000 + below(12000) * slots;
    ds41_engine_t engine;
    engine.max_prefill_chunk = chunk;
    pr::DispatchThresholds &limits = engine.tp4_runtime.limits;
    limits.sp_min_m = below(3) ? 640 : 256 + below(4000);
    limits.pp_min_m = below(3) ? 1025 : 1025 + below(3000);
    limits.kernel_min_m = below(3) ? 1025 : 1025 + below(3000);
    engine.slot_resume_prov.resize(slots);
    engine.slot_history.resize(slots);
    engine.slot_images.resize(slots);
    // The text of each slot, where each row of a picture is told apart.
    std::vector<Tokens> truth(slots);
    // Some of the pictures have as many rows as another one.
    std::vector<Shot> shots;
    for (u32 left = 1 + below(6); left; --left) {
        shots.push_back(shots.size() && below(2) ? shots.back()
            : Shot{(int32_t)(4 + below(below(2) ? 60 : kRows - 3)), 1 + below(90), 1 + below(90)});
    }
    long pictured = 0, pictures = 0;
    engine.slot_checkpoints.resize(slots);
    engine.tp4_runtime.pool.armed.resize(slots);
    engine.tp4_runtime.pool.held = engine.slot_history.data();
    // Often as many as by default, and sometimes no limit, or one that is reached soon.
    const u32 line_most = talks ? 1 + below(4) : below(3) ? 4 : below(5), points_most = below(3) ? 47 : below(6);
    program.ask({slots, capacity, line_most, points_most, chunk, (u32)limits.sp_min_m, (u32)limits.pp_min_m,
                 (u32)limits.kernel_min_m});

    std::vector<Tokens> state(slots);
    std::vector<std::vector<Entry>> entries(slots);
    std::map<u32, Tokens> points;
    std::vector<Past> pasts(slots, Past{});
    std::vector<Tokens> seen;
    std::vector<u64> salts(slots);
    u64 last_id = 0, last_serial = 0;
    long steps = 0, wrong = 0, made = 0, taken[5] = {}, wholes = 0, ended_first = 0, refused = 0, listed[4] = {},
        restarts = 0;
    long passes = 0, cancels = 0, evicts = 0, exact = 0, orders_seen[7] = {}, lists[4] = {}, restarted_to[5] = {},
        few = 0, capped = 0, for_room = 0, faults = 0, spoiled = 0, marked = 0, further = 0;
    // Which requests have computed any entries of each slot, and which of them may have computed something bad.
    std::vector<std::set<u64>> sources(slots);
    std::set<u64> suspects;
    std::vector<int> donor(slots, -1);
    auto say = [&](const char *what, u64 id) {
        if (wrong++ < 8) printf("step %ld, request %lu: %s\n", steps, id, what);
    };
    // Whether a prompt that reuses nothing has a full chunk's kernels here. A short chunk doesn't if the prompt has
    // pictures.
    auto alike = [&](u32 prompt, bool pictured, u32 at) {
        const u32 start = at / chunk * chunk, rows = std::min(chunk, prompt - start);
        return rows <= 1024 ? !pictured : same_class(rows, chunk, limits);
    };
    auto slot_request = [&](u32 slot) -> ActiveReq * {
        for (auto &one : engine.reqs) if (one.second.slot_id == (int)slot) return &one.second;
        return nullptr;
    };
    auto hashes_match = [&](const std::vector<Entry> &all, const Tokens &text, size_t many) {
        u64 hash = 1;
        if (all.size() < many || text.size() < many) return false;
        for (size_t i = 0; i < many; ++i) if (all[i].hash != (hash = mix(hash, text[i]))) return false;
        return true;
    };
    // What the mover does with the orders of an answer.
    auto obey = [&](Reader &reader, const Tokens *whole, int whole_slot) {
        const u32 many = reader.one();
        for (u32 n = 0; n < many; ++n) {
            const u32 kind = reader.one(), slot = reader.one(), a = reader.one(), b = reader.one();
            if (kind > 6) { say("an order that begin doesn't have", 0); exit(1); }
            ++orders_seen[kind];
            if (kind == 0) {
                if (!points.count(b) || points[b].size() != a) {
                    say("restores a checkpoint that isn't there", b);
                    continue;
                }
                state[slot] = points[b];
            } else if (kind == 1) {
                if (state[slot].size() != a) say("keeps another length than the slot has", slot);
                if (points.count(b)) say("keeps under a number that is used", b);
                points[b] = state[slot];
            } else if (kind == 2) {
                if (!points.erase(slot)) say("forgets a number that isn't there", slot);
            } else if (kind == 3) {
                state[slot].clear();
            } else if (kind == 4) {
                ActiveReq *one = slot_request(slot);
                if (!one || one->again != (int)a || entries[slot].size() != b) {
                    say("replays something else", slot);
                    continue;
                }
                if (state[slot].size()) say("replays in a slot that isn't empty", slot);
                state[slot].assign(one->text.begin(), one->text.begin() + a);
            } else if (kind == 6) {
                ActiveReq *one = slot_request(slot);
                if (!one || a + 3 != (u32)one->again ||
                    b != ((u32)blind(one->text[a]) << 20 | blind(one->text[a + 1]) << 10 | blind(one->text[a + 2])))
                    say("other tokens before the rows that run again", slot);
            } else if (kind == 5) {
                if (!whole || (int)slot != whole_slot || state[slot] != *whole) say("samples after another text", slot);
            }
        }
    };
    auto is_bad = [&](u32 slot) {
        for (u64 id : sources[slot]) if (suspects.count(id)) return true;
        return false;
    };
    // The request in this slot had a fault, or the first token of its checkpoint isn't a number. Slots that still run
    // serve nobody and won't be parked. The original does so with the one slot that the request had its pages from.
    auto has_fault = [&](u32 slot) {
        std::vector<bool> before;
        for (u32 s = 0; s < slots; ++s) before.push_back(is_bad(s));
        suspects.insert(sources[slot].begin(), sources[slot].end());
        for (u32 s = 0; s < slots; ++s) {
            if (s == slot || before[s] || !is_bad(s)) continue;
            ++marked;
            further += (int)s != donor[slot];
            if (ActiveReq *one = slot_request(s)) one->resume_no_park = true;
        }
    };
    auto forget_slot = [&](u32 slot) {
        sources[slot].clear();
        donor[slot] = -1;
        engine.slot_resume_prov[slot].reset();
        engine.slot_history[slot].clear();
        engine.slot_images[slot].clear();
        truth[slot].clear();
        engine.slot_checkpoints[slot] = {};
        engine.tp4_runtime.pool.armed[slot] = false;
        entries[slot].clear();
    };
    auto differs = [&](const List &gone, const List &theirs, u64 id) {
        say("others go after a fault or for the limits", id);
        if (wrong > 8) return;
        printf("  C++:");
        for (u32 slot : gone) printf(" %u", slot);
        printf("\n  begin:");
        for (u32 slot : theirs) printf(" %u", slot);
        printf("\n");
    };
    auto leaves = [&](int32_t other, List &gone) {
        engine.parked_mgr.evict_slot(other);
        forget_slot(other);
        gone.push_back(other);
        return true;
    };
    // If several requests end with one pass, `begin` has all their slots parked at once. So marked ones among them go
    // before the first of these requests is done with. `later` has those that are still to come. And the checkpoints of
    // those with a fault are gone. `lost` has their slots.
    std::set<u64> later;
    std::set<u32> lost;
    auto drop_bad = [&](List &gone) {
        for (u32 slot = 0; slot < slots; ++slot) {
            const ActiveReq *one = slot_request(slot);
            const bool ends = one && later.count(one->id);
            if (!is_bad(slot) || (!ends && !engine.parked_mgr.is_parked(slot))) continue;
            if (ends) engine.reqs.erase(one->id);
            leaves(slot, gone);
            ++spoiled;
        }
    };
    auto read_state = [&](Reader &reader, std::vector<std::pair<u32, u32>> &parked, List &active) {
        for (Past &past : pasts) {
            past = {reader.one(), reader.one(), reader.one(), reader.one(), reader.one(), reader.one(), reader.one(),
                    reader.one(), reader.one(), reader.one()};
        }
        for (u32 left = reader.one(); left; --left) { u32 slot = reader.one(); parked.push_back({slot, reader.one()}); }
        for (u32 left = reader.one(); left; --left) active.push_back(reader.one());
        if (reader.at != reader.all.size()) { printf("a long answer\n"); exit(1); }
    };
    // Compares what both remember. `gone` says which slots may have been emptied: those that were parked.
    auto compare = [&](const std::vector<std::pair<u32, u32>> &parked, const List &active) {
        std::vector<bool> is_parked(slots);
        for (auto &one : parked) if (pasts[one.first].held) is_parked[one.first] = true;
        for (u32 slot = 0; slot < slots; ++slot) {
            if (engine.parked_mgr.is_parked(slot) != is_parked[slot]) say("another slot is parked", slot);
            const ActiveReq *one = slot_request(slot);
            const Past &past = pasts[slot];
            if (past.runs != (one != nullptr)) say("another slot runs", slot);
            const u32 known = engine.slot_resume_prov[slot].relaxed_end;
            const u32 kept = engine.slot_checkpoints[slot][0].seq_len;
            if (!one && !is_parked[slot]) {
                if (past.known || past.kept || past.again || past.until || past.as_full || past.reads || past.waits)
                    say("remembers something of a slot that nobody has", slot);
                if (points.count(slot)) say("a checkpoint of nobody", slot);
                continue;
            }
            if (past.known != known) {
                say("knows something else of the entries", slot);
                if (wrong < 9) printf("  %u and %u\n", past.known, known);
            }
            if (past.kept != kept) {
                say("has another checkpoint", slot);
                if (wrong < 9) printf("  %u and %u\n", past.kept, kept);
            }
            if (points.count(slot) != (kept > 0)) say("the mover has another checkpoint", slot);
            if (kept && points.count(slot)) {
                const Tokens &text = one ? one->text : truth[slot], &point = points[slot];
                if (point.size() != kept ||
                    !std::equal(point.begin(), point.end(), text.begin())) say("a checkpoint of another text", slot);
            }
            if (past.salt != salts[slot]) say("another salt", slot);
            if (one) {
                const bool reads = one->prefill_done < (int)one->prompt.size();
                if (past.reads != (reads ? one->prompt.size() : 0)) say("reads another prompt", slot);
                if (past.again != (u32)one->again) say("runs other rows again", slot);
                if (past.waits != one->inflight_hold.active()) say("waits, or doesn't", slot);
                if (past.as_full != one->resume_force_class) say("runs the first chunk with other kernels", slot);
                const u32 to = one->resume_first_chunk ? one->prefill_done + one->resume_first_chunk : 0;
                if (reads && (past.until > past.held ? past.until : 0) != to) say("another first chunk", slot);
            }
        }
        // The same order of use.
        auto by_time = parked;
        std::sort(by_time.begin(), by_time.end(), [](auto &a, auto &b) { return a.second < b.second; });
        u64 before = 0;
        for (auto &one : by_time) {
            const auto *there = engine.parked_mgr.parked(one.first);
            if (!there) continue;
            if (there->lru_tick <= before) say("parked slots were of use in another order", one.first);
            before = there->lru_tick;
        }
        std::vector<std::pair<u64, u32>> all;
        for (auto &one : engine.reqs) all.push_back({one.second.admit_serial, (u32)one.second.slot_id});
        std::sort(all.begin(), all.end());
        bool same = all.size() == active.size();
        for (size_t i = 0; same && i < all.size(); ++i) same = all[i].second == active[i];
        if (!same) say("the running slots are in another order", 0);
    };
    auto leave_parked = [&](const std::vector<std::pair<u32, u32>> &parked, int but) {
        for (u32 slot = 0; slot < slots; ++slot) {
            bool there = (int)slot == but || !engine.parked_mgr.is_parked(slot);
            for (auto &one : parked) there |= one.first == slot;
            if (there) continue;
            engine.parked_mgr.evict_slot(slot);
            forget_slot(slot);
        }
    };

    // What became of a request that wanted a slot: reads the answer and does the same here.
    auto begins = [&](Reader &reader, ActiveReq one, u64 id, const std::vector<Way> &ways, int whole, bool again,
                      bool fault) {
        std::vector<Way> theirs(reader.one());
        for (Way &way : theirs) way = {reader.one(), reader.one(), reader.one(), reader.one(), reader.one()};
        if (!(theirs == ways)) {
            say("other choices", id);
            if (wrong < 9) {
                printf("  prompt %zu, chunk %u, capacity %u, limits %d %d %d\n", one.prompt.size(), chunk, capacity,
                       limits.sp_min_m, limits.pp_min_m, limits.kernel_min_m);
                for (u32 s = 0; s < slots; ++s) {
                    const ActiveReq *q = slot_request(s);
                    const Tokens &text = q ? q->text : truth[s];
                    size_t same = 0;
                    while (same < text.size() && same < one.prompt.size() && text[same] == one.text[same]) ++same;
                    printf("  slot %u: %s, %zu tokens, prompt %zu, %zu the same, "
                           "known %d, done %d, waits %d, again %d\n", s,
                           q ? "runs" : engine.parked_mgr.is_parked(s) ? "parked" : "empty", text.size(),
                           q ? q->prompt.size() : 0, same, engine.slot_resume_prov[s].relaxed_end,
                           q ? q->prefill_done : 0,
                           q ? q->inflight_hold.active() : 0, q ? q->again : 0);
                }
                for (const Way &w : ways) printf("  C++: %u slot %u: %u %u %u\n", w.kind, w.slot, w.a, w.b, w.c);
                for (const Way &w : theirs) printf("  begin: %u slot %u: %u %u %u\n", w.kind, w.slot, w.a, w.b, w.c);
            }
        }
        if (theirs.size()) ++listed[std::min<size_t>(3, theirs.size())];
        const Tokens prompt(one.text.begin(), one.text.begin() + one.prompt.size());
        const u32 went = reader.one();
        if (went != 1) {
            ++(went == 0 ? refused : ended_first);
            if ((went == 3) != (whole >= 0 && fault)) say("a fault of the first token", id);
            if (went == 3) {
                List gone;
                ++faults;
                has_fault(whole);
                drop_bad(gone);
                if (gone != reader.list()) say("others go after a fault of the first token", id);
            }
            if (again) say("a request that waited was refused", id);
            const size_t orders = reader.at;
            // The orders come before the state, and nothing in the state has to do with them here.
            obey(reader, whole >= 0 ? &prompt : nullptr, whole);
            (void)orders;
            std::vector<std::pair<u32, u32>> parked;
            List active;
            read_state(reader, parked, active);
            leave_parked(parked, -1);
            compare(parked, active);
            return;
        }
        const u32 slot = reader.one(), choice = reader.one(), hold = reader.one();
        const size_t orders = reader.at;
        // The state is at the end, and says which parked slots are gone.
        reader.at += 1 + 4 * (size_t)reader.all[reader.at];
        std::vector<std::pair<u32, u32>> parked;
        List active;
        read_state(reader, parked, active);
        const bool some = choice < theirs.size();
        const Way way = some ? theirs[choice] : Way{4, 0, 0, 0, 0};
        ++(again ? restarted_to : taken)[way.kind];
        if (hold != (way.kind == 0)) say("a hold without a reason", id);
        const u32 P = one.prompt.size();
        std::set<u64> from;
        if (way.kind < 4) {
            if (is_bad(way.slot)) say("goes on from a slot after a fault", id);
            if (way.kind) from = sources[way.slot];
        }
        // From here on as the original does with the slot that it got.
        if (way.kind == 3) {
            if (way.slot != slot) say("adopts another slot", id);
            engine.parked_mgr.adopt_slot(slot);
            engine.slot_resume_prov[slot].adopt_checkpoint(way.a);
            entries[slot].resize(way.a);
        }
        const std::vector<Entry> lent = way.kind == 1 || way.kind == 2 ? entries[way.slot] : std::vector<Entry>{};
        pr::Provenance known = way.kind == 1 || way.kind == 2 ? engine.slot_resume_prov[way.slot] : pr::Provenance{};
        if (way.kind == 2) engine.parked_mgr.touch(way.slot);
        leave_parked(parked, way.kind == 3 ? (int)slot : -1);
        if (way.kind != 3) {
            forget_slot(slot);
            salts[slot] = 0;
        }
        from.insert(id);
        sources[slot] = from;
        donor[slot] = way.kind == 1 || way.kind == 2 ? (int)way.slot : -1;
        one.resume_no_park = false;
        one.slot_id = slot;
        one.admit_serial = ++last_serial;
        one.inflight_hold = {};
        one.again = one.resume_first_chunk = one.prefill_done = 0;
        one.resume_force_class = false;
        one.share_link = {};
        u32 has = 0;
        if (way.kind == 0) {
            const ActiveReq *lead = nullptr;
            for (auto &other : engine.reqs) if (other.first == way.a) lead = &other.second;
            if (!lead || lead->slot_id != (int)way.slot) { say("waits for nobody", id); exit(1); }
            one.inflight_hold.leader_id = way.a;
            one.inflight_hold.leader_serial = lead->admit_serial;
            one.inflight_hold.leader_done = lead->prefill_done;
            one.inflight_hold.keep_len = way.b;
        } else if (way.kind == 1) {
            // As the original does for a child of a plan of level 2.
            known.strict_end = std::min(known.strict_end, pr::floor_to(way.a, chunk));
            known.strict_frozen = true;
            known.relaxed_end = std::min<int32_t>(known.relaxed_end, way.b);
            engine.slot_resume_prov[slot] = known;
            one.again = one.prefill_done = way.a;
            one.taken = way.b;
            one.resume_first_chunk = way.b + way.c - way.a;
            engine.tp4_runtime.pool.armed[slot] = true;
            has = way.b;
        } else if (way.kind < 4) {
            if (way.kind == 2) {
                known.adopt_checkpoint(way.a);
                engine.slot_resume_prov[slot] = known;
                if (way.a == P && P >= 512) engine.slot_checkpoints[slot][0].seq_len = P;
            }
            one.prefill_done = way.a;
            one.resume_first_chunk = way.b;
            one.resume_force_class = way.c;
            has = way.a;
        }
        if (way.kind == 1 || way.kind == 2) {
            // Only a parked donor makes it one conversation with this one.
            if (engine.parked_mgr.is_parked(way.slot))
                one.share_link = {(int32_t)way.slot, engine.parked_mgr.parked_serial(way.slot),
                                  pr::shared_prefix_tokens(has)};
            if (lent.size() < has) { say("shares more than there is", id); exit(1); }
            entries[slot].assign(lent.begin(), lent.begin() + has);
        }
        // What it begins with is what a prompt has that reuses nothing.
        if (!hashes_match(entries[slot], one.text, has)) say("shares the pages of another text", id);
        if (has && has < P) {
            for (u32 i = 0; i < has; ++i) if (!entries[slot][i].full || !alike(P, one.marks.size(), i)
                || entries[slot][i].shown != ds41::prefix_image::vision_class_at(one.marks, i, chunk)) {
                say("another kernel wrote what it shares", id);
                if (wrong < 9) {
                    printf("  row %u of %u, kind %u from slot %u, %u %u %u, chunk %u, full %d alike %d, shown %d\n", i, P, way.kind,
                        way.slot, way.a, way.b, way.c, chunk, entries[slot][i].full, alike(P, one.marks.size(), i), entries[slot][i].shown);
                    for (const auto &mark : one.marks) printf("  picture %d to %d\n", mark.start, mark.end());
                    for (u32 k = 1; k < has; ++k) if (entries[slot][k].full != entries[slot][k - 1].full
                        || entries[slot][k].shown != entries[slot][k - 1].shown) printf("  from %u on: full %d shown %d\n", k,
                        entries[slot][k].full, entries[slot][k].shown);
                }
                break;
            }
        }
        one.reused = has > 0 && has < P;
        truth[slot].assign(one.text.begin(), one.text.begin() + (way.kind == 1 ? one.again : has));
        engine.slot_history[slot] = blind(truth[slot]);
        engine.slot_images[slot] = one.marks;
        salts[slot] = one.cache_salt_id;
        engine.reqs[id] = one;
        const size_t end = reader.at;
        reader.at = orders;
        obey(reader, whole >= 0 ? &prompt : nullptr, whole);
        reader.at = end;
        const u32 should = way.kind == 1 ? way.a : has;
        if (state[slot].size() != should ||
            !std::equal(state[slot].begin(), state[slot].end(), one.text.begin())) say("begins with another state", id);
        compare(parked, active);
    };
    auto some_limits = [&] {
        Tokens all;
        for (u32 slot = 0; slot < slots; ++slot) all.push_back(talks || below(12) ? 0x7fffffff : below(20000));
        if (below(40) == 0) all.resize(below(slots + 1));
        return all;
    };
    // Ends a request, and then does as `enforce_parked_limits_locked`. Adds the slots that went after a fault, or for
    // the limits.
    auto finish = [&](u64 id, bool keep, bool fault, List &gone) {
        const ActiveReq one = engine.reqs[id];
        // A slot with rows to run again has these entries from another one.
        const u32 slot = one.slot_id, held = entries[slot].size();
        engine.reqs.erase(id);
        if (fault) has_fault(slot);
        if (!keep || fault || held == 0) { forget_slot(slot); drop_bad(gone); return; }
        Tokens text(one.text.begin(), one.text.begin() + held);
        truth[slot] = text;
        engine.slot_history[slot] = blind(text);
        engine.tp4_runtime.pool.armed[slot] = false;
        std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry> list;
        if (engine.slot_checkpoints[slot][0].valid()) list.push_back({0, engine.slot_checkpoints[slot][0].seq_len});
        if (!engine.parked_mgr.park_slot_in_namespace(slot, blind(text), list, 0, one.cache_salt_id, true, one.share_link))
            say("can't be parked", id);
        if (one.resume_no_park != is_bad(slot)) say("the marks differ", id);
        // `begin` parks it first, and then says that it goes.
        drop_bad(gone);
        if (!engine.parked_mgr.is_parked(slot)) return;
        const size_t before = gone.size();
        if (line_most > 0)
            for (int32_t other : engine.parked_mgr.lineage_cap_victims(slot, line_most)) leaves(other, gone);
        capped += gone.size() - before;
        auto over = [&] {
            u32 points = 0;
            for (u32 s = 0; s < slots; ++s) points += engine.slot_checkpoints[s][0].valid() && !lost.count(s);
            return points > points_most;
        };
        const size_t between = gone.size();
        auto oldest = [&](int32_t stays) { return engine.parked_mgr.select_lru_evict_slot(stays); };
        auto leave = [&](int32_t other) { return leaves(other, gone); };
        ds41::prefix_limits::evict_while(over, oldest, leave, slot);
        for_room += gone.size() - between;
    };

    while ((made < count || engine.reqs.size()) && wrong < 20) {
        ++steps;
        // Often another request comes while a long prompt is read, and begins like it.
        const bool soon = seen.size() && seen.back().size() > 3000 && below(3) == 0;
        const u32 what = soon ? 0 : below(100);
        // While each slot has a request, most new ones would be refused.
        const bool room = engine.reqs.size() < slots || below(12) == 0;
        if (made < count && ((what < 30 && room) || engine.reqs.empty())) {
            ActiveReq one;
            const u64 id = ++last_id;
            ++made;
            if (seen.size() && (soon || below(8))) {
                const u32 back = soon ? 0 : below(std::min<u64>(seen.size(), below(3) ? 4 : 30));
                const Tokens &base = seen[seen.size() - 1 - back];
                u32 cut = base.size();
                const u32 way = below(6);
                if (way == 0) cut = 1 + below(base.size());
                if (way == 1) cut -= std::min<u32>(base.size() - 1, below(300));
                if (way == 2) cut -= std::min<u32>(base.size() - 1, below(3000));
                one.prompt.assign(base.begin(), base.begin() + cut);
            }
            u32 more = one.prompt.empty() ? 1 + below(below(2) ? 900 : talks ? 3000 : 12000) : 0;
            if (!one.prompt.empty() && below(4)) more = below(3) ? 1 + below(1200) : below(3) ? 1 + below(6000)
                : 128 * (1 + below(60)) - one.prompt.size() % 128;
            if (below(5) == 0 && more > 0) more = more / 1024 * 1024 + below(3);
            for (; more; --more) one.prompt.push_back(below(1000));
            // Or it goes on from a parked slot with a checkpoint, or has just the same prompt.
            std::vector<u32> with_point;
            for (u32 slot = 0; slot < slots; ++slot)
                if (engine.parked_mgr.is_parked(slot) && engine.slot_checkpoints[slot][0].valid())
                    with_point.push_back(slot);
            int like = -1;
            if (with_point.size() && below(10) < (talks ? 7 : 1)) {
                like = with_point[below(with_point.size())];
                const Tokens &history = truth[like];
                one.prompt.assign(history.begin(), history.begin() + engine.slot_checkpoints[like][0].seq_len);
                for (more = below(3) ? 1 + below(3000) : 0; more; --more) one.prompt.push_back(below(1000));
            }
            if (one.prompt.empty()) one.prompt.push_back(1);
            if (one.prompt.size() > 20000) one.prompt.resize(20000);
            {
                // Another picture in the place of one, and sometimes new ones.
                for (const auto &old : marks_in(one.prompt, shots)) {
                    if (below(12)) continue;
                    const int32_t which = below(shots.size());
                    for (int32_t at = 0; at < std::min(old.len, shots[which].rows); ++at)
                        one.prompt[old.start + at] = kFirst + which * kRows + at;
                }
                for (u32 left = below(4) ? 0 : 1 + below(3); left; --left) {
                    const int32_t which = below(shots.size()), rows = shots[which].rows;
                    if (rows > (int32_t)one.prompt.size()) continue;
                    const int32_t from = below(one.prompt.size() - rows + 1);
                    for (int32_t at = 0; at < rows; ++at) one.prompt[from + at] = kFirst + which * kRows + at;
                }
                marks_in(one.prompt, shots);
                one.marks = marks_in(one.prompt, shots);
                pictured += one.marks.size() > 0;
                pictures += one.marks.size();
            }
            one.text = one.prompt;
            one.prompt = blind(one.text);
            one.most = 2 + below(below(3) ? 6 : 40);
            one.has_stop = below(2);
            one.stop = below(1000);
            one.cache_salt_id = like >= 0 ? salts[like] : below(8) ? 0 : 1 + below(2);
            one.id = id;
            const Tokens limits_ = some_limits();
            const bool fault = below(40) == 0;
            const u32 token = fault ? ~0u : one.has_stop && below(10) == 0 ? one.stop : below(1000);
            std::vector<Way> ways;
            int whole = -1;
            const List bounds(limits_.begin(), limits_.end());
            if (original(&engine, one.prompt, one.marks, one.cache_salt_id, bounds, ways, whole)) return 1;
            List message{0, (u32)id, one.most, one.has_stop, one.stop, (u32)one.cache_salt_id};
            put(message, limits_);
            put(message, one.prompt);
            put(message, one.marks);
            message.push_back(token);
            const List answer = program.ask(message);
            Reader reader{answer};
            const bool has = reader.one();
            const int from = has ? (int)reader.one() : -1;
            if (from != whole) {
                say("another slot has the whole prompt", id);
                if (wrong < 9) printf("  %d and %d\n", from, whole);
            }
            seen.push_back(one.text);
            if (has) { ++wholes; one.text.push_back(token); one.made = 1; }
            if (has && (fault || (one.has_stop && token == one.stop))) ways.clear();
            begins(reader, one, id, ways, from, false, fault);
        } else if (what < 90 && engine.reqs.size()) {
            // A pass, often for one slot alone, as the original runs long chunks.
            List message{1};
            const bool single = below(3), usual = below(8) != 0;
            std::vector<u32> can;
            for (auto &one : engine.reqs) if (!one.second.inflight_hold.active()) can.push_back(one.second.slot_id);
            if (can.empty()) { say("all wait", 0); break; }
            std::sort(can.begin(), can.end());
            const u32 only = can[below(can.size())];
            const bool solo = slot_request(only)->resume_force_class;
            u32 asked = 0;
            for (u32 slot = 0; slot < slots; ++slot) {
                ActiveReq *one = slot_request(slot);
                u32 rows = 0;
                if (one && !one->inflight_hold.active() &&
                    (slot == only || (!single && !solo && !one->resume_force_class && below(3)))) {
                    rows = 1;
                    if (one->prefill_done < (int)one->prompt.size()) {
                        rows = one->prompt.size() - pasts[slot].held;
                        rows = std::min(rows, chunk);
                        const u32 limit = pasts[slot].until > pasts[slot].held ? pasts[slot].until - pasts[slot].held
                            : rows;
                        rows = std::min(rows, limit);
                        // With a picture left, a chunk always has all the rows that it may have.
                        if (!usual && one->marks.empty()) { rows = 1 + below(rows); ++few; one->usual = false; }
                    }
                }
                asked += rows > 0;
                message.push_back(rows);
            }
            if (asked == 0) { say("nothing to run", 0); break; }
            ++passes;
            const List parts = program.ask(message);
            Reader part{parts};
            const u32 many = part.one();
            if (many != asked) say("another count of parts", 0);
            List given{below(12) != 0, many};
            std::vector<u64> ids;
            std::vector<bool> failed;
            for (u32 n = 0; n < many; ++n) {
                const u32 slot = part.one(), from = part.one();
                Tokens rows(part.one());
                for (int32_t &x : rows) x = part.one();
                ActiveReq *one = slot_request(slot);
                if (!one) { say("runs a slot without a request", slot); return 1; }
                ids.push_back(one->id);
                const u32 m = rows.size(), P = one->prompt.size(), at = one->prefill_done;
                const bool reads = at < P;
                if (state[slot].size() != from) say("a part that doesn't begin where the state is", one->id);
                if (reads && from != at) say("a chunk that begins somewhere else", one->id);
                bool same = from + m <= one->text.size();
                for (u32 i = 0; same && i < m; ++i) same = rows[i] == blind(one->text[from + i]);
                if (!same) { say("runs other tokens", one->id); return 1; }
                state[slot].insert(state[slot].end(), one->text.begin() + from, one->text.begin() + from + m);
                if (!std::equal(state[slot].begin(), state[slot].end(), one->text.begin()))
                    { say("runs after another text", one->id); return 1; }
                const bool full = reads && many == 1 && (m <= 1024 ? one->marks.empty() : same_class(m, chunk, limits));
                // `drive` says that a chunk runs like one with a picture where the original does.
                const bool shown = reads && m > 1024
                    && ds41::prefix_image::chunk_vision_class(one->marks, from, from + m, chunk, one->reused);
                u64 hash = entries[slot].size() ? entries[slot].back().hash : 1;
                for (u32 i = entries[slot].size(); i < from + m; ++i)
                    entries[slot].push_back({hash = mix(hash, one->text[i]), full, shown});
                if (reads) {
                    const pr::DispatchThresholds now = prefix_dispatch_thresholds(&engine);
                    if (many == 1) engine.slot_resume_prov[slot].observe_prefill_chunk(at, m, P, chunk, now,
                        one->marks.empty());
                    else one->usual = false;
                    one->prefill_done += m;
                    // `resume_rows_left`
                    one->resume_first_chunk = one->resume_force_class ? one->resume_first_chunk - m : 0;
                    one->resume_force_class = one->resume_first_chunk > 0;
                    one->again = 0;
                    engine.tp4_runtime.pool.armed[slot] = false;
                }
                truth[slot].assign(one->text.begin(), one->text.begin() + from + m);
                engine.slot_history[slot] = blind(truth[slot]);
                // Now and then a row has numbers that aren't any. Then nothing of the slot may be used again.
                const bool makes = from + m == one->text.size();
                failed.push_back(below(talks ? 50 : 150) == 0);
                if (failed.back()) {
                    ++faults;
                    given.push_back(1);
                    given.push_back(~0u);
                    continue;
                }
                const u32 token = one->has_stop && below(15) == 0 ? one->stop : below(1000);
                given.push_back(1);
                given.push_back(token);
                if (makes) { one->text.push_back(token); ++one->made; }
                if (reads && one->prefill_done >= (int)P) {
                    const bool ends = (one->has_stop && token == one->stop) || one->made >= one->most;
                    if (P >= (ends ? 256u : 512u)) engine.slot_checkpoints[slot][0].seq_len = P;
                    if (one->reused && one->usual) {
                        ++exact;
                        for (u32 i = 0; i < P; ++i) if (entries[slot][i].full != alike(P, one->marks.size(), i) || (alike(P, one->marks.size(), i)
                            && entries[slot][i].shown != ds41::prefix_image::vision_class_at(one->marks, i, chunk))) {
                            say("other kernels than without reuse", one->id);
                            break;
                        }
                    }
                }
            }
            const List answer = program.ask(given);
            Reader reader{answer};
            std::vector<bool> ended;
            for (u32 n = 0; n < many; ++n) ended.push_back(reader.one());
            const List theirs = reader.list();
            List gone;
            obey(reader, nullptr, -1);
            std::vector<std::pair<u32, u32>> parked;
            List active;
            read_state(reader, parked, active);
            for (u32 n = 0; n < many; ++n) {
                const u32 slot = engine.reqs[ids[n]].slot_id;
                if (ended[n] && given[0] && !failed[n] && entries[slot].size()) later.insert(ids[n]);
                if (failed[n]) lost.insert(slot);
            }
            for (u32 n = 0; n < many; ++n) {
                later.erase(ids[n]);
                if (!engine.reqs.count(ids[n])) continue;
                const ActiveReq &one = engine.reqs[ids[n]];
                const bool ends = failed[n] || (one.made > 0 &&
                    ((one.has_stop && one.text.back() == (int)one.stop) || one.made >= one.most));
                if (ends != ended[n]) say("ends, or doesn't", ids[n]);
                if (ended[n]) { seen.push_back(one.text); finish(ids[n], given[0], failed[n], gone); }
            }
            if (gone != theirs) differs(gone, theirs, passes);
            lost.clear();
            leave_parked(parked, -1);
            compare(parked, active);
        } else if (what < 95 && engine.reqs.size()) {
            auto it = engine.reqs.begin();
            std::advance(it, below(engine.reqs.size()));
            const u64 id = it->first;
            const bool keep = below(6);
            ++cancels;
            const List answer = program.ask({2, (u32)it->second.slot_id, keep});
            Reader reader{answer};
            if (!reader.one()) say("can't be cancelled", id);
            const List theirs = reader.list();
            obey(reader, nullptr, -1);
            std::vector<std::pair<u32, u32>> parked;
            List active;
            read_state(reader, parked, active);
            List gone;
            finish(id, keep, false, gone);
            if (gone != theirs) differs(gone, theirs, id);
            leave_parked(parked, -1);
            compare(parked, active);
        } else if (engine.parked_mgr.parked_count()) {
            u32 slot = below(slots);
            while (!engine.parked_mgr.is_parked(slot)) slot = (slot + 1) % slots;
            ++evicts;
            const List answer = program.ask({3, slot});
            Reader reader{answer};
            if (!reader.one()) say("can't be emptied", slot);
            if (reader.list().size()) say("others go for the limits", slot);
            obey(reader, nullptr, -1);
            std::vector<std::pair<u32, u32>> parked;
            List active;
            read_state(reader, parked, active);
            leave_parked(parked, -1);
            compare(parked, active);
        }
        // Requests whose wait is over begin again, in the order in which they came.
        std::vector<u64> held;
        for (auto &one : engine.reqs) if (one.second.inflight_hold.active()) held.push_back(one.first);
        std::sort(held.begin(), held.end());
        for (u64 id : held) {
            ActiveReq one = engine.reqs[id];
            const auto lead = engine.reqs.find(one.inflight_hold.leader_id);
            const bool found = lead != engine.reqs.end();
            if (!pr::hold_needs_plan(one.inflight_hold, found, found ? lead->second.admit_serial : 0, false, false,
                                     found ? lead->second.prefill_done : 0)) continue;
            ++restarts;
            const Tokens limits_ = some_limits();
            std::vector<Way> ways;
            int whole = -1;
            const List bounds(limits_.begin(), limits_.end());
            if (original(&engine, one.prompt, one.marks, one.cache_salt_id, bounds, ways, whole)) return 1;
            List message{4, (u32)one.slot_id};
            put(message, limits_);
            const List answer = program.ask(message);
            Reader reader{answer};
            const u32 old = one.slot_id;
            engine.reqs.erase(id);
            if (whole >= 0) {
                // Then the original's list has the whole prompt first. A request that waited has no first token yet, so
                // here it begins with a page less, or with something else.
                ways.clear();
                Reader peek{answer};
                for (u32 left = peek.one(); left; --left)
                    ways.push_back({peek.one(), peek.one(), peek.one(), peek.one(), peek.one()});
                ++lists[0];
            }
            begins(reader, one, id, ways, -1, true, false);
            if (engine.reqs.count(id) && engine.reqs[id].slot_id != (int)old &&
                !engine.reqs[id].inflight_hold.active()) ++lists[1];
        }
    }
    for (auto &one : points) if (!pasts[one.first].kept) say("a checkpoint is left", one.first);
    printf("%ld requests, %ld steps, %ld passes, %ld cancelled, %ld emptied, %ld restarts, %ld refused, "
           "%ld short chunks\n",
           made, steps, passes, cancels, evicts, restarts, refused, few);
    printf("began: %ld waiting, %ld with rows again, %ld sharing, %ld adopting, %ld with nothing; "
           "%ld had the whole prompt, and %ld of them ended\n",
           taken[0], taken[1], taken[2], taken[3], taken[4], wholes, ended_first);
    printf("after a wait: %ld, %ld, %ld, %ld, %ld; %ld with the whole prompt, %ld in another slot\n", restarted_to[0],
           restarted_to[1], restarted_to[2], restarted_to[3], restarted_to[4], lists[0], lists[1]);
    printf("lists with one, two, more choices: %ld, %ld, %ld; "
           "orders: %ld restore, %ld keep, %ld forget, %ld reset, %ld replay, %ld choose\n",
           listed[1], listed[2], listed[3], orders_seen[0], orders_seen[1], orders_seen[2], orders_seen[3],
           orders_seen[4], orders_seen[5]);
    printf("on purpose: %ld whole prompts with small chunks, %ld with another first chunk, %ld only here, "
           "%ld a page shorter, %ld not here; %ld prompts have all kernels of one without reuse\n",
           small_chunks, other_first, more_first, shorter, dropped, exact);
    printf("for the limits: %ld of a line, %ld for checkpoints; %ld rows without numbers\n", capped, for_room, faults);
    printf("after a fault: %ld slots marked, %ld of them beyond the one with the pages; %ld parked slots went\n",
           marked, further, spoiled);
    printf("%ld prompts with %ld pictures\n", pictured, pictures);
    printf("%ld wrong\n", wrong);
    return wrong != 0;
}
