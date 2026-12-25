// Compares `order`, and the page counts of `plan`, with include/ds41_sched.hpp, include/ds41_engram_queue_lookahead.hpp
// and include/ds41_kv_layout.hpp.
//
//   bazel build //tests/order_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include tests/order_diff.cpp -o order_diff
//   ./order_diff 20000 1 bazel-bin/tests/order_run/order_run
//
// Each round lets a queue of prompts run turn by turn, as the scheduler does, until it is empty or 40 turns are over.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds41_engram_queue_lookahead.hpp"
#include "ds41_sched.hpp"

struct Question {
    uint32_t kind, a, b, c, d, e, f;
};

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "order_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    std::mt19937_64 random(std::strtoull(argv[2], nullptr, 10));
    auto below = [&](uint64_t n) { return static_cast<uint32_t>(random() % n); };

    std::vector<Question> asked;
    std::vector<uint64_t> want;
    long turns = 0, shorts = 0, longs = 0, yields = 0, stays = 0, allowed = 0, copies = 0, full_waits = 0, reads = 0;
    for (long round = 0; round < rounds; ++round) {
        ds41::PrefillOrder order;
        order.srtf = below(4) != 0;
        order.max_wait_turns = below(2) ? 24 : below(6);
        const int32_t short_most = below(2) ? 512 : 256;
        const int32_t chunk = below(3) ? 2048 : int32_t(below(5000));
        const int32_t short_count = below(8) ? 4 : int32_t(below(6));
        const bool fair = below(8) != 0;
        ds41::PrefillFairness fairness;
        std::vector<ds41::PrefillQueueItem> queue;
        auto join = [&] {
            ds41::PrefillQueueItem item;
            do {
                item.request_id = below(3) ? below(30) : random();
            } while (std::any_of(queue.begin(), queue.end(), [&](const auto& q) { return q.request_id == item.request_id; }));
            // Often the same few lengths, so that later fields decide.
            item.total_tokens = below(2) ? int32_t(below(short_most + 2)) : below(2) ? 1000 * int32_t(1 + below(3)) : int32_t(below(20000));
            item.remaining_tokens = below(4) ? item.total_tokens : int32_t(below(item.total_tokens + 1));
            item.wait_turns = below(3) ? 0 : below(30);
            item.unblock_tokens = below(3) ? 0 : int32_t(below(2) ? 1024 * (1 + below(3)) : below(6000));
            queue.push_back(item);
        };
        for (uint32_t n = below(9); n > 0; --n) join();
        asked.push_back({0, 0, 0, 0, 0, 0, 0});
        for (int turn = 0; turn < 40 && !queue.empty(); ++turn) {
            for (const auto& q : queue)
                asked.push_back({1, uint32_t(q.request_id), uint32_t(q.request_id >> 32), uint32_t(q.remaining_tokens),
                                 uint32_t(q.total_tokens), q.wait_turns, uint32_t(q.unblock_tokens)});
            for (int n = 0; n < 2; ++n) {
                const uint64_t id = below(8) ? queue[below(queue.size())].request_id : random();
                const int32_t run = below(2) ? chunk : int32_t(below(4000));
                asked.push_back({3, uint32_t(id), uint32_t(id >> 32), order.srtf, order.max_wait_turns,
                                 uint32_t(short_most), uint32_t(run)});
                const bool yes = ds41::prefill_must_yield_after_chunk(queue, id, short_most, order, run);
                (yes ? yields : stays) += 1;
                want.push_back(yes);
            }
            // Another prompt runs its last rows now. Whose rows should be read meanwhile?
            for (int n = 0; n < 2; ++n) {
                namespace after = ds41::engram_queue_lookahead;
                const bool others = below(2);
                const uint32_t rows = below(2) ? 1 + below(600) : 1 + below(20000);
                std::vector<after::Prompt> waiting;
                for (size_t at = 0; at < queue.size(); ++at) waiting.push_back({queue[at], int32_t(at), true});
                const after::Turn now{-2, int32_t(rows), chunk, short_most, short_count, others, true};
                const after::Next next = after::pick(waiting, now, fairness, order);
                asked.push_back({6, uint32_t(order.srtf) | uint32_t(others) << 1, order.max_wait_turns, uint32_t(short_most),
                                 uint32_t(short_count), uint32_t(chunk), uint32_t(fairness.consecutive_short) | rows << 2});
                want.push_back(next.rows ? next.request_id : 0);
                want.push_back(uint64_t(next.rows));
                reads += next.rows > 0;
            }
            asked.push_back({2, order.srtf, order.max_wait_turns, uint32_t(short_most), uint32_t(short_count),
                             uint32_t(chunk), fair});
            const auto plan = ds41::plan_interleaved_prefill(queue, chunk, short_most, short_count,
                                                             fair ? &fairness : nullptr, order);
            want.push_back(plan.size());
            for (const auto& s : plan) {
                want.push_back(s.request_id);
                want.push_back(uint64_t(s.chunk_tokens));
                want.push_back(s.is_short);
                (s.is_short ? shorts : longs) += 1;
            }
            want.push_back(uint64_t(fairness.consecutive_short));
            full_waits += fairness.consecutive_short == ds41::PrefillFairness::kMaxShortTurns;
            ++turns;
            for (auto& q : queue) {
                const auto ran = std::find_if(plan.begin(), plan.end(), [&](const auto& s) { return s.request_id == q.request_id; });
                if (ran == plan.end()) {
                    ++q.wait_turns;
                } else {
                    q.wait_turns = 0;
                    q.remaining_tokens -= ran->chunk_tokens;
                    q.unblock_tokens = std::max(0, q.unblock_tokens - ran->chunk_tokens);
                }
            }
            // One that is done may stay for a turn.
            queue.erase(std::remove_if(queue.begin(), queue.end(), [&](const auto& q) { return q.remaining_tokens <= 0 && below(4); }),
                        queue.end());
            if (!below(4)) join();
        }
        for (int n = 0; n < 4; ++n) {
            static const uint32_t ratios[] = {1, 2, 8, 128};
            const uint32_t ratio = below(2) ? ratios[below(4)] : 1 + below(200);
            const uint32_t base = below(2) ? below(1 << 20) : 64 * ratio * below(40), end = base + below(400);
            const uint32_t held = below(2) ? below(20000) : base / ratio / 64 + below(3);
            asked.push_back({4, base, end, ratio, held, 0, 0});
            const auto pages = ds41::kv_layout::kv_fork_pages(int(base), int(end), int(ratio), int(held));
            want.push_back(uint64_t(pages.shared));
            want.push_back(uint64_t(pages.needed));
            want.push_back(pages.copy_tail);
            copies += pages.copy_tail;

            const uint32_t slots = below(70);
            // Near the most rows that fit, or anywhere.
            const uint32_t tokens = below(3) ? 858993000u - 26 * slots * below(4) + below(1200) : uint32_t(random());
            const uint32_t context = below(4) ? below((1 << 20) + 2) : uint32_t(random());
            asked.push_back({5, slots, tokens, context, 0, 0, 0});
            const bool fits = ds41::kv_layout::kv_valid_capacity(slots, tokens, context);
            want.push_back(fits);
            allowed += fits;
        }
    }

    const std::string stem = "order_diff." + std::string(argv[2]);
    std::ofstream(stem + ".in", std::ios::binary)
        .write(reinterpret_cast<const char*>(asked.data()), std::streamsize(asked.size() * sizeof(Question)));
    const std::string command = std::string(argv[3]) + " < " + stem + ".in > " + stem + ".out";
    if (std::system(command.c_str()) != 0) {
        std::fprintf(stderr, "the program failed\n");
        return 1;
    }
    std::vector<uint64_t> got(want.size() + 1);
    std::ifstream file(stem + ".out", std::ios::binary);
    file.read(reinterpret_cast<char*>(got.data()), std::streamsize(got.size() * 8));
    if (size_t(file.gcount()) != want.size() * 8) {
        std::fprintf(stderr, "%ld bytes, and not %zu\n", long(file.gcount()), want.size() * 8);
        return 1;
    }
    for (size_t at = 0; at < want.size(); ++at) {
        if (got[at] != want[at]) {
            std::fprintf(stderr, "number %zu: %llu, and the C++ has %llu\n", at, (unsigned long long)got[at],
                         (unsigned long long)want[at]);
            return 1;
        }
    }
    std::printf("All the same: %ld turns with %ld short and %ld long slices, %ld times after three short turns; %ld times "
                "another prompt's rows can be read ahead; %ld yields and %ld stays; %ld forks, %ld of them with a copy; %ld pools, %ld of them allowed\n",
                turns, shorts, longs, full_waits, reads, yields, stays, rounds * 4, copies, rounds * 4, allowed);
    return 0;
}
