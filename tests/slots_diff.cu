// Compares `Slots` of `pool` with `Ds41KvPool`, which it replaces, on random operations. The C++ runs as it is, on
// memory of the host: tests/fake_cuda.cpp stands in for the CUDA runtime. After each operation
//  - both have the same tables, up to the names of their pages, the same counts and as many free pages;
//  - in both, each slot still reads, in every entry, what was written for it.
// DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   nvcc -std=c++17 -O1 -c -I$DS41/include -I$DS41/src tests/slots_diff.cu -o slots_diff.o
//   g++ -std=c++17 -O1 slots_diff.o tests/fake_cuda.cpp -ldl -o slots_diff
//   ./slots_diff COUNT SEED slots_run
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <unordered_map>
#include <unordered_set>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <dlfcn.h>

#define private public
#define DS41_TP4_RUNTIME_TU 1
#include "ds41_tp4_runtime.hpp"
#include "ds41_c1_gpu_pipeline.cuh"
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

namespace {
using ds41::runtime::Ds41KvPool;
constexpr int kSources = 4, kRows = 64;
const int kRatio[kSources] = {2, 2, 2, 1};

struct Table { int count = 0; std::vector<int> pages; };
struct Copy { int from, to; };
struct State { int status = 0; std::vector<Copy> copies; int free = 0; std::vector<Table> tables; };
struct Op { uint32_t kind, slot, from, tokens, room; };
enum { kReset, kAppend, kTruncate, kFork };

[[noreturn]] void fail(const char* what, int turn, size_t at) {
    std::fprintf(stderr, "turn %d, operation %zu: %s\n", turn, at, what);
    std::exit(1);
}

std::vector<uint8_t> run(char** command, const std::vector<uint32_t>& input) {
    char in[] = "/tmp/slots-in-XXXXXX", out[] = "/tmp/slots-out-XXXXXX";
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
std::vector<int> shape(const State& state) {
    std::map<int, int> names;
    std::vector<int> all;
    const auto name = [&](int page) { return names.emplace(page, int(names.size())).first->second; };
    for (const auto& table : state.tables) {
        all.push_back(table.count);
        all.push_back(int(table.pages.size()));
        for (int page : table.pages) all.push_back(name(page));
    }
    return all;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s COUNT SEED PROGRAM [ARG...]\n", argv[0]); return 2; }
    std::mt19937_64 rng(std::strtoull(argv[2], nullptr, 10));
    const auto any = [&](int64_t low, int64_t high) { return int(std::uniform_int_distribution<int64_t>(low, high)(rng)); };
    const int turns = std::atoi(argv[1]);
    uint64_t total = 0, failures[4] = {}, done[4] = {}, copies = 0, sharing = 0, winners = 0, ended = 0;
    for (int turn = 0; turn < turns; ++turn) {
        const int slots = any(2, 7), longest = 64 * any(4, 40), tokens = any(1, any(0, 1) ? 700 : 6000);
        Ds41KvPool pool;
        if (!pool.init(slots, tokens, 1, longest, nullptr)) fail("init", turn, 0);
        const int pages = pool.total_pages_;
        std::vector<Op> ops;
        std::vector<State> states;
        std::vector<std::vector<uint64_t>> held(size_t(slots) * kSources);  // What each table has to read.
        std::vector<std::vector<std::vector<uint64_t>>> history;
        std::vector<int> length(size_t(slots), 0);
        uint64_t mark = 0;
        const size_t stride = size_t(kRows) * ds41::kKvEntryBytes;
        const auto entry = [&](int page, int row) -> uint64_t& {
            return *reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(pool.d_comp_kv_fp4_pool_) + size_t(page) * stride + size_t(row) * ds41::kKvEntryBytes);
        };
        const auto note = [&](Op op, int status) {
            State state;
            state.status = status;
            state.free = pool.free_mapped_pages_();
            for (int slot = 0; slot < slots; ++slot) for (int source = 0; source < kSources; ++source) {
                Table table{pool.slot_comp_len_[slot][source], pool.host_page_tables_[slot][source]};
                const int32_t* row = pool.d_page_tables_ + (slot * kSources + source) * pool.max_pages_per_slot_;
                const auto& want = held[size_t(slot) * kSources + source];
                if (table.count != int(want.size())) fail("the C++ has another count", turn, ops.size());
                for (int i = 0; i < pool.max_pages_per_slot_; ++i)
                    if (row[i] != (i < int(table.pages.size()) ? table.pages[size_t(i)] : -1)) fail("the C++ device table differs", turn, ops.size());
                for (int i = 0; i < table.count; ++i)
                    if (entry(table.pages[size_t(i / kRows)], i % kRows) != want[size_t(i)]) fail("the C++ reads another entry", turn, ops.size());
                state.tables.push_back(std::move(table));
            }
            ops.push_back(op); states.push_back(std::move(state)); history.push_back(held);
            ++total; ++(status ? done : failures)[op.kind];
        };
        const auto clear = [&](int slot) {
            length[size_t(slot)] = 0;
            for (int source = 0; source < kSources; ++source) held[size_t(slot) * kSources + source].clear();
        };
        const auto holds_pages = [&](int slot) {  // An append that found no room may leave some.
            const auto& tables = pool.host_page_tables_[slot];
            return std::any_of(tables.begin(), tables.end(), [](const auto& table) { return !table.empty(); });
        };
        const auto reset = [&](int slot) {
            if (!pool.reset_slot(slot, nullptr)) fail("reset_slot", turn, ops.size());
            clear(slot);
        };
        const auto append = [&](int slot, int size) {
            bool ok = true;
            for (int source = 0; source < kSources && ok; ++source) ok = pool.ensure_compressed_capacity(slot, source, size / kRatio[source], nullptr);
            if (ok) {
                for (int source = 0; source < kSources; ++source) {
                    auto& want = held[size_t(slot) * kSources + source];
                    const auto& table = pool.host_page_tables_[slot][source];
                    for (int i = int(want.size()); i < size / kRatio[source]; ++i) {
                        want.push_back(++mark);
                        entry(table[size_t(i / kRows)], i % kRows) = mark;
                    }
                    pool.set_slot_comp_len(slot, source, size / kRatio[source]);
                }
                pool.set_slot_seq_len(slot, size);
                length[size_t(slot)] = size;
            }
            note({kAppend, uint32_t(slot), 0, uint32_t(size), 0}, ok);
            return ok;
        };
        const auto truncate = [&](int slot, int size) {
            const bool ok = pool.truncate_slot(slot, size, nullptr);
            if (ok) {
                length[size_t(slot)] = size;
                for (int source = 0; source < kSources; ++source) held[size_t(slot) * kSources + source].resize(size_t(size / kRatio[source]));
            } else {
                reset(slot);  // The engine gives up the request.
            }
            note({kTruncate, uint32_t(slot), 0, uint32_t(size), 0}, ok);
            return ok;
        };
        const auto take = [&](int to, int from, int size) {
            for (int source = 0; source < kSources; ++source) {
                const auto& old = held[size_t(from) * kSources + source];
                held[size_t(to) * kSources + source].assign(old.begin(), old.begin() + size / kRatio[source]);
            }
        };
        const int steps = any(1, 60);
        for (int step = 0; step < steps; ++step) {
            const int slot = any(0, slots - 1), choice = any(0, 99);
            const int now = length[size_t(slot)];
            if (choice < 40) {
                append(slot, std::min(longest, now + (any(0, 1) ? any(0, 12) : any(0, 500))));
            } else if (choice < 60) {
                // With nothing to drop, the C++ keeps the pages of an append that found no room for all. Rattle doesn't.
                if (now > 0) truncate(slot, any(0, 1) ? std::max(0, now - any(1, 9)) : any(0, now - 1));
            } else if (choice < 67) {
                reset(slot);
                note({kReset, uint32_t(slot), 0, 0, 0}, 1);
            } else {
                const int from = (slot + any(1, slots - 1)) % slots;
                const int there = length[size_t(from)];
                if (now != 0 || holds_pages(slot)) { reset(slot); note({kReset, uint32_t(slot), 0, 0, 0}, 1); }
                if (there == 0) continue;
                if (choice < 78 && there >= 128) {
                    const int size = 128 * any(1, there / 128);
                    if (!pool.share_prefix_pages(slot, from, size)) fail("share_prefix_pages", turn, ops.size());
                    take(slot, from, size); length[size_t(slot)] = size; ++sharing;
                    note({kFork, uint32_t(slot), uint32_t(from), uint32_t(size), uint32_t(size)}, 1);
                } else if (choice < 89) {
                    const int size = any(1, there);
                    int32_t counts[kSources];
                    for (int source = 0; source < kSources; ++source) counts[source] = size / kRatio[source];
                    const bool ok = pool.clone_prefix_pages(slot, from, size, counts);
                    if (ok) { take(slot, from, size); length[size_t(slot)] = size; ++sharing; }
                    note({kFork, uint32_t(slot), uint32_t(from), uint32_t(size), uint32_t(size)}, ok);
                } else {
                    // A second guess for a token, in a slot of its own while the first one goes on.
                    const int depth = any(0, 6), more = any(1, 3);
                    if (there + 9 + more > longest) continue;
                    const bool ok = pool.prepare_fork_slots(from, 1, &slot, there, &depth, nullptr, &more);
                    if (ok) take(slot, from, there);
                    note({kFork, uint32_t(slot), uint32_t(from), uint32_t(there), uint32_t(there + depth + 1 + more)}, ok);
                    if (!ok) continue;
                    const bool grown = append(from, there + 8);
                    const int won = grown && any(0, 1) ? any(1, more) : 0;
                    if (won) {
                        // The C++ does these at once. If there is no room, the request ends. The engine reserves
                        // the pages before, so that a request never gets there.
                        const int size = there + depth + 1 + won;
                        int left = pool.free_mapped_pages_();
                        for (int source = 0; source < kSources; ++source)
                            left += int(pool.host_page_tables_[from][source].size()) - (size / kRatio[source] + kRows - 1) / kRows;
                        const bool room = pool.finish_fork_slots(from, 0, nullptr, won);
                        if (room != (left >= 0)) fail("finish_fork_slots", turn, ops.size());
                        clear(slot);
                        if (!room) {
                            reset(from);
                            ops.push_back({kReset, uint32_t(slot), 0, 0, 0});
                            states.push_back({-1, {}, 0, {}}); history.push_back({});
                            note({kReset, uint32_t(from), 0, 0, 0}, 1);
                            ++ended;
                            continue;
                        }
                        for (int source = 0; source < kSources; ++source) {
                            auto& want = held[size_t(from) * kSources + source];
                            const auto& table = pool.host_page_tables_[from][source];
                            want.resize(size_t((there + depth + 1) / kRatio[source]));
                            for (int i = int(want.size()); i < size / kRatio[source]; ++i) {
                                want.push_back(++mark);
                                entry(table[size_t(i / kRows)], i % kRows) = mark;
                            }
                        }
                        length[size_t(from)] = size;
                        ops.push_back({kTruncate, uint32_t(from), 0, uint32_t(there + depth + 1), 0});
                        states.push_back({-1, {}, 0, {}}); history.push_back({});
                        ops.push_back({kAppend, uint32_t(from), 0, uint32_t(size), 0});
                        states.push_back({-1, {}, 0, {}}); history.push_back({});
                        ++winners;
                    } else {
                        if (!pool.finish_fork_slots(from, -1, nullptr)) fail("finish_fork_slots", turn, ops.size());
                        clear(slot);
                    }
                    note({kReset, uint32_t(slot), 0, 0, 0}, 1);
                }
            }
        }
        // The same operations in Rattle.
        std::vector<uint32_t> input{uint32_t(pages), uint32_t(slots)};
        for (const auto& op : ops) input.insert(input.end(), {op.kind, op.slot, op.from, op.tokens, op.room});
        const auto output = run(argv + 3, input);
        size_t at = 0;
        const auto word = [&](size_t op) {
            if (at + 8 > output.size()) fail("the output ends early", turn, op);
            uint64_t value; std::memcpy(&value, output.data() + at, 8); at += 8;
            return int(value);
        };
        std::vector<uint64_t> memory(size_t(pages) * kRows, 0);
        std::vector<int> before(size_t(slots) * kSources, 0);
        for (size_t op = 0; op < ops.size(); ++op) {
            State state;
            state.status = word(op);
            state.copies.resize(size_t(word(op)));
            for (auto& copy : state.copies) { copy.from = word(op); copy.to = word(op); }
            state.free = word(op);
            for (int i = 0; i < slots * kSources; ++i) {
                Table table{word(op), {}};
                table.pages.resize(size_t(word(op)));
                for (auto& page : table.pages) page = word(op);
                state.tables.push_back(std::move(table));
            }
            for (const auto& copy : state.copies) {
                std::copy_n(memory.begin() + copy.from * kRows, kRows, memory.begin() + copy.to * kRows);
                ++copies;
            }
            if (state.status == 2) fail("Rattle's precondition doesn't hold", turn, op);
            const auto& want = states[op];
            if (want.status < 0) {
                if (state.status != 1) fail("Rattle has no room for the winner", turn, op);
                for (size_t i = 0; i < before.size(); ++i) before[i] = std::min(before[i], state.tables[i].count);
                if (ops[op].kind == kAppend) {
                    const size_t next = op + 1;
                    for (int source = 0; source < kSources; ++source) {
                        const size_t i = size_t(ops[op].slot) * kSources + source;
                        for (int row = before[i]; row < state.tables[i].count; ++row)
                            memory[size_t(state.tables[i].pages[size_t(row / kRows)]) * kRows + row % kRows] = history[next][i][size_t(row)];
                        before[i] = state.tables[i].count;
                    }
                }
                continue;
            }
            if (state.status != want.status) fail("one of them fails", turn, op);
            if (state.free != want.free) {
                std::fprintf(stderr, "Rattle has %d free pages and the C++ %d after operation %u of slot %u from %u, %u tokens and room %u\n",
                             state.free, want.free, ops[op].kind, ops[op].slot, ops[op].from, ops[op].tokens, ops[op].room);
                fail("another count of free pages", turn, op);
            }
            if (shape(state) != shape(want)) fail("other tables", turn, op);
            for (size_t i = 0; i < state.tables.size(); ++i) {
                const auto& table = state.tables[i];
                if (ops[op].kind == kAppend && i / kSources == ops[op].slot)
                    for (int row = before[i]; row < table.count; ++row)
                        memory[size_t(table.pages[size_t(row / kRows)]) * kRows + row % kRows] = history[op][i][size_t(row)];
                before[i] = table.count;
            }
            for (size_t i = 0; i < state.tables.size(); ++i)
                for (int row = 0; row < state.tables[i].count; ++row)
                    if (memory[size_t(state.tables[i].pages[size_t(row / kRows)]) * kRows + row % kRows] != history[op][i][size_t(row)])
                        fail("Rattle's tables read another entry", turn, op);
        }
        if (at != output.size()) fail("the output is too long", turn, ops.size());
    }
    std::printf("%d turns, %llu operations agree: %llu appends and %llu without room, %llu truncations and %llu without, "
                "%llu forks and %llu without; %llu prefixes shared, %llu second guesses won and %llu without room, %llu pages copied\n",
                turns, (unsigned long long)total, (unsigned long long)done[kAppend], (unsigned long long)failures[kAppend],
                (unsigned long long)done[kTruncate], (unsigned long long)failures[kTruncate], (unsigned long long)done[kFork],
                (unsigned long long)failures[kFork], (unsigned long long)sharing, (unsigned long long)winners, (unsigned long long)ended, (unsigned long long)copies);
    return 0;
}
