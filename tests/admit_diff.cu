// Compares `Memory` of `admit` with the admission of the C++, on random requests: its loop, budget, parked slots and
// page pool run as they are, on memory of the host. After each step both have admitted, evicted and refused the same,
// chosen the same way to begin and the same slot, and have the same tables, parked slots and order of last use, and as
// many free pages, once the C++ has counted those off that its requests may still need.
// DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   tests/admission_parts.sh $DS41 parts
//   nvcc -std=c++17 -O1 -c -Iparts -I$DS41/include -I$DS41/src tests/admit_diff.cu -o admit_diff.o
//   g++ -std=c++17 -O1 admit_diff.o tests/fake_cuda.cpp -ldl -o admit_diff
//   ./admit_diff COUNT SEED admit_run
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#define private public
#define DS41_TP4_RUNTIME_TU 1
#include "ds41_tp4_runtime.hpp"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include <cuda.h>

namespace ds41::runtime {
#define KERNEL(name) template <class... A> __global__ void name(A...) {}
KERNEL(rt_kv_restore_carry_kernel)
KERNEL(rt_kv_spec_snapshot_batch_kernel)
KERNEL(rt_kv_win_ring_restore_kernel)
KERNEL(rt_kv_win_ring_snapshot_kernel)
KERNEL(rt_fork_commit_carry_from_spec_even_kernel)
KERNEL(rt_fork_commit_win_ring_kernel)
KERNEL(rt_fork_copy_single_comp_entry_kernel)
#include "runtime/21_kv_pool.cuh"
}  // namespace ds41::runtime

// The engine has types of these names too, so that `main` has to be in here.
namespace test {
using ds41::ParkedSlotPrefixManager;
using ds41::runtime::Ds41KvPool;
namespace pr = ds41::prefix_resume;
constexpr int kSources = 4, kRows = 64;
const int kRatio[kSources] = {2, 2, 2, 1};

// What the admission reads of the engine.
struct Request {
    bool cancelled = false;
    int32_t slot_id = -1;
    std::vector<int32_t> prompt;
    struct { int32_t max_tokens = 0; } params;
    ds41::ParkedShareLink share_link{};
    int end() const { return int(prompt.size()) + params.max_tokens; }
};
struct Runtime {
    Ds41KvPool pool;
    Ds41KvPool& kv_pool() { return pool; }
    const Ds41KvPool& kv_pool() const { return pool; }
};
struct ds41_engine_t {
    bool use_tp4_runtime = true, kv_vmm_enabled = false;
    Runtime tp4_runtime;
    ParkedSlotPrefixManager parked_mgr;
    std::unordered_map<uint64_t, Request> reqs;
    std::vector<uint8_t> slot_in_use;
    struct { uint32_t max_slots = 0, world_size = 4; } cfg;
    struct Part { int32_t first, rows; };
    struct {
        std::vector<int32_t> slot_ids, positions;
        std::vector<Part> parts;
        bool active() const { return false; }
    } slice;
    std::vector<int> gone;
};
enum ds41_status_t { DS41_OK, DS41_ERR_ADMISSION, DS41_ERR_INTERNAL, DS41_ERR_OOM_FLOOR };
struct Params { uint64_t request_id = 0; };

bool evict_parked_slot_lockstep_locked(ds41_engine_t* engine, int32_t slot) {
    if (!engine->parked_mgr.evict_slot(slot) || !engine->tp4_runtime.pool.reset_slot(slot, nullptr)) return false;
    engine->slot_in_use[size_t(slot)] = 0;
    engine->gone.push_back(slot);
    return true;
}
bool ensure_kv_vmm_pages_lockstep_locked(ds41_engine_t*, int, int, int32_t, bool, bool*) { return true; }

#include "functions.inc"

struct Resume { int donor, tokens; bool live; };
struct Wish { std::vector<Resume> resumes; int parked = -1, hit = 0; bool may_share = false; int end = 1; };
struct Got {
    ds41_status_t status;
    int choice = 0, slot = -1;
    Got(ds41_status_t status = DS41_OK) : status(status) {}
};

// `submit` from the choice of a plan to the slot. The parts between are those of 14_c_api.cuh.
Got submit(ds41_engine_t* engine, const Wish& wish, uint64_t kv_pool_tokens, uint64_t id) {
    Params given{id};
    const Params* params = &given;
    const uint64_t req_prompt = uint64_t(wish.end), req_max_tok = 0;
    const int resumes = int(wish.resumes.size());
    pr::ResumeFallbacks resume_fallbacks;
    pr::Plan resume_plan{};
    int32_t resume_donor = -1;
    bool resume_unsafe = false, resume_live = false, inflight_hold = false, share_plan = false;
    for (int i = resumes - 1; i >= 0; --i) {
        resume_fallbacks.displace({resume_plan, resume_donor, resume_unsafe});
        resume_plan = pr::Plan{};
        resume_plan.found = true;
        resume_plan.keep_len = resume_plan.replay_start = wish.resumes[size_t(i)].tokens;
        resume_plan.prompt_len = wish.end;
        resume_plan.first_chunk = i;  // Only names it.
        resume_donor = wish.resumes[size_t(i)].donor;
        resume_live = wish.resumes[size_t(i)].live;
    }
    ParkedSlotPrefixManager::MatchResult park_match_ckpt{};
    if (wish.parked >= 0) { park_match_ckpt.found = true; park_match_ckpt.slot_id = wish.parked; park_match_ckpt.ckpt_id = 0; park_match_ckpt.hit_len = wish.hit; }
    auto park_match = resume_plan.found ? ParkedSlotPrefixManager::MatchResult{} : park_match_ckpt;
    const auto compute_share_plan = [&]() {
        share_plan = pr::share_plan_wanted(resume_plan.found, park_match.found, false, true, wish.may_share, wish.may_share);
    };
#include "fallbacks.inc"
    compute_share_plan();
    drop_unsafe_consuming();
#include "budget.inc"
    Got got;
    got.status = ensure_admission_budget();
    if (got.status != DS41_OK) return got;

    auto& runtime = engine->tp4_runtime.pool;
    Request request;
    request.prompt.resize(size_t(wish.end));
    if (resume_plan.found) {
        got.choice = resume_plan.first_chunk;
        got.slot = alloc_slot_locked(engine);
        if (got.slot < 0 || !runtime.share_prefix_pages(got.slot, resume_donor, resume_plan.keep_len)) got.status = DS41_ERR_INTERNAL;
        if (!resume_live) request.share_link = {resume_donor, engine->parked_mgr.parked_serial(resume_donor), pr::shared_prefix_tokens(resume_plan.keep_len)};
    } else if (share_plan) {
        got.choice = resumes;
        got.slot = alloc_slot_locked(engine);
        int32_t counts[kSources];
        for (int source = 0; source < kSources; ++source) counts[source] = park_match.hit_len / kRatio[source];
        if (got.slot < 0 || !runtime.clone_prefix_pages(got.slot, park_match.slot_id, park_match.hit_len, counts)) got.status = DS41_ERR_INTERNAL;
        engine->parked_mgr.touch(park_match.slot_id);
        request.share_link = {park_match.slot_id, engine->parked_mgr.parked_serial(park_match.slot_id), pr::shared_prefix_tokens(park_match.hit_len)};
    } else if (park_match.found) {
        got.choice = resumes + (wish.may_share ? 1 : 0);
        got.slot = park_match.slot_id;
        if (!engine->parked_mgr.adopt_slot(got.slot) || !runtime.truncate_slot(got.slot, park_match.hit_len, nullptr)) got.status = DS41_ERR_INTERNAL;
    } else {
        got.choice = resumes + (wish.parked >= 0 ? 1 + (wish.may_share ? 1 : 0) : 0);
        got.slot = alloc_slot_locked(engine);
        if (got.slot < 0) got.status = DS41_ERR_INTERNAL;
    }
    request.slot_id = got.slot;
    engine->reqs.emplace(id, std::move(request));
    return got;
}

struct Table { int count = 0; std::vector<int> pages; };
struct Parked { int slot, tokens; uint64_t time; };
struct State {
    std::vector<uint64_t> answer;
    int free = 0;
    std::vector<Parked> parked;  // By slot.
    std::vector<Table> tables;
};

[[noreturn]] void fail(const char* what, int turn, size_t at) {
    std::fprintf(stderr, "turn %d, operation %zu: %s\n", turn, at, what);
    std::exit(1);
}

std::vector<uint8_t> run(char** command, const std::vector<uint32_t>& input) {
    char in[] = "/tmp/admit-in-XXXXXX", out[] = "/tmp/admit-out-XXXXXX";
    const int in_file = mkstemp(in), out_file = mkstemp(out);
    if (in_file < 0 || out_file < 0) { std::perror("mkstemp"); std::exit(2); }
    unlink(in); unlink(out);
    const size_t bytes = input.size() * 4;
    if (write(in_file, input.data(), bytes) != ssize_t(bytes)) { std::perror("write"); std::exit(2); }
    lseek(in_file, 0, SEEK_SET);
    const pid_t child = fork();
    if (child == 0) { dup2(in_file, 0); dup2(out_file, 1); execvp(command[0], command); _exit(127); }
    int status = 0;
    waitpid(child, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { std::fprintf(stderr, "%s: status %d\n", command[0], status); std::exit(1); }
    std::vector<uint8_t> output(size_t(lseek(out_file, 0, SEEK_END)));
    if (pread(out_file, output.data(), output.size(), 0) != ssize_t(output.size())) std::exit(2);
    close(in_file); close(out_file);
    return output;
}

// Names pages by where they first are, so that only which tables share which pages is left.
std::vector<int> shape(const std::vector<Table>& tables) {
    std::map<int, int> names;
    std::vector<int> all;
    for (const auto& table : tables) {
        all.push_back(table.count);
        for (int i = 0; i < (table.count + kRows - 1) / kRows; ++i)
            all.push_back(names.emplace(table.pages.at(size_t(i)), int(names.size())).first->second);
    }
    return all;
}

std::vector<int> by_use(std::vector<Parked> parked) {
    std::sort(parked.begin(), parked.end(), [](const Parked& a, const Parked& b) { return a.time < b.time; });
    std::vector<int> slots;
    for (const auto& one : parked) slots.push_back(one.slot);
    return slots;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s COUNT SEED PROGRAM [ARG...]\n", argv[0]); return 2; }
    std::mt19937_64 rng(std::strtoull(argv[2], nullptr, 10));
    const auto any = [&](int64_t low, int64_t high) { return int(std::uniform_int_distribution<int64_t>(low, high)(rng)); };
    const int turns = std::atoi(argv[1]);
    enum { kResume, kLive, kShare, kAdopt, kCold, kCounts };
    uint64_t total = 0, chosen[kCounts] = {}, given_up = 0, refused = 0, evicted = 0, parks = 0;
    for (int turn = 0; turn < turns; ++turn) {
        const int slots = any(1, 8), capacity = any(1, any(0, 1) ? 900 : 6000), longest = std::max(64, capacity + 200);
        ds41_engine_t engine;
        engine.cfg.max_slots = uint32_t(slots);
        engine.slot_in_use.assign(size_t(slots), 0);
        auto& pool = engine.tp4_runtime.pool;
        if (!pool.init(slots, capacity, 1, longest, nullptr)) fail("init", turn, 0);
        std::vector<uint32_t> input{uint32_t(slots), uint32_t(capacity)};
        std::vector<State> states;
        std::vector<int> ends;  // How far the request of each slot goes, for each state.
        uint64_t ids = 0;
        const auto note = [&](std::vector<uint64_t> answer) {
            State state;
            state.answer = std::move(answer);
            ds41::KvAdmissionBudget budget;
            reserve_active_kv_budget_locked(&engine, &pool, budget);
            state.free = pool.total_pages() - pool.used_pages() - budget.pages;
            for (int slot = 0; slot < slots; ++slot) {
                if (const auto* one = engine.parked_mgr.parked(slot)) state.parked.push_back({slot, one->kv_tokens, one->lru_tick});
                for (int source = 0; source < kSources; ++source)
                    state.tables.push_back({pool.slot_comp_len_[slot][source], pool.host_page_tables_[slot][source]});
            }
            for (int slot = 0; slot < slots; ++slot) {
                int end = -1;
                for (const auto& [_, request] : engine.reqs) if (request.slot_id == slot) end = request.end();
                ends.push_back(end);
            }
            states.push_back(std::move(state));
            ++total;
        };
        const auto pick = [&](const auto& all) { return *std::next(all.begin(), any(0, int64_t(all.size()) - 1)); };
        const int steps = any(1, 80);
        for (int step = 0; step < steps; ++step) {
            const int what = any(0, 99);
            std::vector<int> parked, running;
            for (int slot = 0; slot < slots; ++slot) if (engine.parked_mgr.is_parked(slot)) parked.push_back(slot);
            for (const auto& [_, request] : engine.reqs) running.push_back(int(request.slot_id));
            std::sort(running.begin(), running.end());
            if (what < 45) {
                Wish wish;
                const auto resume = [&](int slot, bool live) {
                    const int tokens = pool.slot_comp_len_[slot][kSources - 1];
                    if (tokens >= 128) wish.resumes.push_back({slot, 128 * any(1, tokens / 128), live});
                };
                if (!running.empty() && any(0, 3) == 0) resume(pick(running), true);
                if (!parked.empty() && any(0, 2) == 0) resume(pick(parked), false);
                if (!parked.empty() && any(0, 3) == 0) resume(pick(parked), false);
                if (!parked.empty() && any(0, 2) != 0) {
                    wish.parked = pick(parked);
                    wish.hit = any(1, engine.parked_mgr.parked_slot_kv_tokens(wish.parked));
                    wish.may_share = any(0, 1);
                }
                wish.end = any(1, any(0, 9) == 0 ? longest : 1 + capacity / any(1, 6));
                for (const auto& one : wish.resumes) wish.end = std::max(wish.end, one.tokens + any(0, 9));
                wish.end = std::max(wish.end, wish.hit + any(0, 9));
                std::vector<std::array<uint32_t, 3>> choices;
                for (const auto& one : wish.resumes) choices.push_back({1, uint32_t(one.donor), uint32_t(one.tokens)});
                if (wish.parked >= 0 && wish.may_share) choices.push_back({0, uint32_t(wish.parked), uint32_t(wish.hit)});
                if (wish.parked >= 0) choices.push_back({2, uint32_t(wish.parked), uint32_t(wish.hit)});
                input.insert(input.end(), {0, uint32_t(wish.end), uint32_t(choices.size())});
                for (const auto& one : choices) input.insert(input.end(), one.begin(), one.end());
                engine.gone.clear();
                const Got got = submit(&engine, wish, uint64_t(capacity), ++ids);
                if (got.status == DS41_ERR_ADMISSION) {
                    if (!engine.gone.empty()) fail("the C++ evicted slots and then refused", turn, states.size());
                    ++refused;
                    note({0});
                    continue;
                }
                if (got.status != DS41_OK) fail("the C++ failed", turn, states.size());
                std::vector<uint64_t> answer{1, uint64_t(got.slot), uint64_t(got.choice), engine.gone.size()};
                answer.insert(answer.end(), engine.gone.begin(), engine.gone.end());
                evicted += engine.gone.size();
                given_up += uint64_t(got.choice);
                const int count = int(wish.resumes.size());
                ++chosen[got.choice < count ? (wish.resumes[size_t(got.choice)].live ? kLive : kResume)
                         : wish.parked < 0 ? kCold : wish.may_share && got.choice == count ? kShare
                         : got.choice == int(choices.size()) - 1 ? kAdopt : kCold];
                note(std::move(answer));
            } else if (what < 78) {
                if (running.empty()) continue;
                const int slot = pick(running);
                Request* request = nullptr;
                for (auto& [_, one] : engine.reqs) if (one.slot_id == slot) request = &one;
                const int now = pool.slot_comp_len_[slot][kSources - 1], end = request->end();
                if (any(0, 19) == 0) {
                    const bool less = now > 0 && any(0, 1);
                    input.insert(input.end(), {1, uint32_t(slot), uint32_t(less ? any(0, now - 1) : end + any(1, 9))});
                    note({0});
                    continue;
                }
                const int size = any(0, 2) == 0 ? end : any(now, end);
                for (int source = 0; source < kSources; ++source) {
                    if (!pool.ensure_compressed_capacity(slot, source, size / kRatio[source], nullptr)) fail("the C++ has no page left for a request that it admitted", turn, states.size());
                    pool.set_slot_comp_len(slot, source, size / kRatio[source]);
                }
                pool.set_slot_seq_len(slot, size);
                input.insert(input.end(), {1, uint32_t(slot), uint32_t(size)});
                note({1});
            } else if (what < 96) {
                if (running.empty()) continue;
                const int slot = pick(running);
                const bool keep = any(0, 7) != 0;
                const int now = pool.slot_comp_len_[slot][kSources - 1];
                auto it = engine.reqs.begin();
                while (it->second.slot_id != slot) ++it;
                const bool stays = keep && engine.parked_mgr.park_slot(slot, std::vector<int32_t>(size_t(now)), {}, true, it->second.share_link);
                engine.reqs.erase(it);
                if (!stays) {
                    if (!pool.reset_slot(slot, nullptr)) fail("reset_slot", turn, states.size());
                    engine.slot_in_use[size_t(slot)] = 0;
                }
                parks += stays;
                input.insert(input.end(), {2, uint32_t(slot), uint32_t(keep)});
                note({uint64_t(stays)});
            } else {
                if (parked.empty()) continue;
                const int slot = pick(parked);
                if (!evict_parked_slot_lockstep_locked(&engine, slot)) fail("evict", turn, states.size());
                input.insert(input.end(), {3, uint32_t(slot), 0});
                note({1});
            }
        }
        // The same requests in Rattle.
        const auto output = run(argv + 3, input);
        size_t at = 0;
        for (size_t op = 0; op < states.size(); ++op) {
            const auto word = [&]() {
                if (at + 8 > output.size()) fail("the output ends early", turn, op);
                uint64_t value; std::memcpy(&value, output.data() + at, 8); at += 8;
                return value;
            };
            const auto& want = states[op];
            for (size_t i = 0; i < want.answer.size(); ++i) {
                const uint64_t value = word();
                if (value != want.answer[i]) {
                    std::fprintf(stderr, "number %zu of the answer is %llu, and the C++ has %llu\n", i, (unsigned long long)value, (unsigned long long)want.answer[i]);
                    fail("another answer", turn, op);
                }
                if (i == 2) word();  // The count of copies. The tables tell what they have to hold.
            }
            const int free = int(word());
            if (free != want.free) { std::fprintf(stderr, "Rattle has %d free pages and the C++ %d\n", free, want.free); fail("another count of free pages", turn, op); }
            std::vector<Parked> parked(static_cast<size_t>(word()));
            for (auto& one : parked) { one.slot = int(word()); one.tokens = int(word()); word(); one.time = word(); }
            if (by_use(parked) != by_use(want.parked)) fail("another order of last use", turn, op);
            std::sort(parked.begin(), parked.end(), [](const Parked& a, const Parked& b) { return a.slot < b.slot; });
            for (size_t i = 0; i < parked.size(); ++i) if (parked[i].tokens != want.parked[i].tokens) fail("other tokens are parked", turn, op);
            std::vector<Table> tables(size_t(slots) * kSources);
            for (size_t i = 0; i < tables.size(); ++i) {
                auto& table = tables[i];
                table.count = int(word());
                table.pages.resize(size_t(word()));
                for (auto& page : table.pages) page = int(word());
                const int end = ends[op * size_t(slots) + i / kSources];
                const int need = end < 0 ? int(want.tables[i].pages.size()) : (end / kRatio[i % kSources] + kRows - 1) / kRows;
                if (int(table.pages.size()) != need) fail("another count of pages in a table", turn, op);
            }
            if (shape(tables) != shape(want.tables)) fail("other tables", turn, op);
        }
        if (at != output.size()) fail("the output is too long", turn, states.size());
    }
    std::printf("%d turns, %llu operations agree: %llu requests resumed a parked slot, %llu a running one, %llu shared, %llu adopted and "
                "%llu began cold; %llu choices given up, %llu requests refused, %llu slots parked and %llu evicted\n",
                turns, (unsigned long long)total, (unsigned long long)chosen[kResume], (unsigned long long)chosen[kLive],
                (unsigned long long)chosen[kShare], (unsigned long long)chosen[kAdopt], (unsigned long long)chosen[kCold],
                (unsigned long long)given_up, (unsigned long long)refused, (unsigned long long)parks, (unsigned long long)evicted);
    return 0;
}
}  // namespace test

int main(int argc, char** argv) { return test::main(argc, argv); }
