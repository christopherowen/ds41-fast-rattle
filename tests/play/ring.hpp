// The movers of all ranks in one process, and the ring between them.

#pragma once

#include "mover.hpp"

#include <random>
#include <utility>

namespace play {

struct Failure { std::string why; };
inline void fail_unless(bool so, const std::string &why) { if (!so) throw Failure{why}; }

struct Rng {
    std::mt19937_64 all;
    explicit Rng(u64 seed) : all(seed) {}
    u64 operator()() { return all(); }
    u32 below(u32 n) { return all() % n; }
    u32 within(u32 least, u32 most) { return least + below(most - least + 1); }
    bool once_in(u32 n) { return below(n) == 0; }
    // Small ones are as likely as large ones.
    u32 scaled(u32 most) { u32 top = most; while (top > 1 && below(3)) top = (top + 1) / 2; return within(1, top); }
};

// The memory of each rank in MiB, without that of the slabs. `docs/engine.md` says what an engine does with it: before
// its mover gets a `Map`, it looks if so much would stay free.
struct Memory {
    std::array<u64, kRanks> have{~0ull >> 1, ~0ull >> 1, ~0ull >> 1, ~0ull >> 1};
    u64 slab = 0, floor = 0;  // what a slab takes, and what always stays free
    u32 late = 0;  // the ranks whose memory for the next `Map` takes too long to come, as bits
};

// The four movers, and the ring between them. All get the same orders. If a rank has no memory for a `Map`, those that
// have done it get an `Unmap`. It's the same if a rank's memory takes too long to come.
struct Ring {
    std::vector<Mover> ranks;
    Memory memory;
    // What the last order became: which ranks got it, as bits, and what they got.
    std::vector<std::pair<u32, List>> given;
    explicit Ring(Breaker *breaker) { for (int rank = 0; rank < kRanks; ++rank) ranks.emplace_back(breaker); }
    // The first order of each rank.
    static std::vector<List> loads(u32 most, u32 pages, u32 slab, const std::string &pack) {
        std::vector<List> all;
        for (u32 rank = 0; rank < kRanks; ++rank) {
            List words{rank, most, pages, slab, 1, (u32)pack.size()};
            words.resize(words.size() + (pack.size() + 3) / 4);
            memcpy(&words[6], pack.data(), pack.size());
            all.push_back(message(kLoad, words));
        }
        return all;
    }
    void load(const std::vector<List> &orders) {
        for (u32 rank = 0; rank < kRanks; ++rank) ranks[rank].obey(orders[rank]);
    }
    // The memory of a rank, and of the one that has the least.
    u64 free(int rank) const {
        const u64 taken = ranks[rank].slabs() * memory.slab;
        return memory.have[rank] > taken ? memory.have[rank] - taken : 0;
    }
    u64 least() const {
        u64 least = free(0);
        for (int rank = 1; rank < kRanks; ++rank) least = std::min(least, free(rank));
        return least;
    }

    // Rank 0's answer.
    List obey(const List &order) {
        given.assign(1, {(1 << kRanks) - 1, order});
        if (!order.empty() && order[0] == kRow) {
            List answer;
            std::vector<List> alone;
            tried(0, [&] { alone = in_a_row(order); return std::vector<u64>(); });
            for (const List &one : alone) answer = all_obey(one);
            return answer;
        }
        if (order.empty() || order[0] != kMap) return all_obey(order);
        u32 can = 0;
        for (int rank = 0; rank < kRanks; ++rank) {
            if ((u64)order.at(2) * memory.slab + memory.floor <= free(rank)) can |= 1 << rank;
        }
        can &= ~std::exchange(memory.late, 0);
        if (can == (1 << kRanks) - 1) return all_obey(order);
        const List back = message(kUnmap, List(order.begin() + 2, order.end()));
        for (int rank = 0; rank < kRanks; ++rank) {
            if (!(can >> rank & 1)) continue;
            for (const List &one : {order, back}) tried(rank, [&] { return ranks[rank].obey(one); });
        }
        given = {{can, order}, {can, back}};
        return message(kFull, {});
    }

private:
    List all_obey(const List &order) {
        std::vector<u64> sums;
        for (int rank = 0; rank < kRanks; ++rank) add(sums, tried(rank, [&] { return ranks[rank].obey(order); }), rank);
        while (!sums.empty()) {
            std::vector<u64> next;
            for (int rank = 0; rank < kRanks; ++rank) add(next, tried(rank, [&] { return ranks[rank].hear(sums); }),
                rank);
            sums = next;
        }
        for (int rank = 1; rank < kRanks; ++rank) fail_unless(ranks[rank].answer()[0] == ranks[0].answer()[0]
            && ranks[rank].answer().size() == ranks[0].answer().size(), "two ranks answer in other ways");
        return ranks[0].answer();
    }

    template <class F> static std::vector<u64> tried(int rank, F work) {
        try { return work(); } catch (const Refused &refused) {
            throw Failure{text("the mover of rank %d refuses: ", rank) + refused.why}; }
    }
    static void add(std::vector<u64> &sums, const std::vector<u64> &more, int rank) {
        if (rank == 0) sums.assign(more.size(), 0);
        fail_unless(sums.size() == more.size(), "two ranks want other sums");
        for (size_t at = 0; at < sums.size(); ++at) sums[at] += more[at];
    }
};

}  // namespace play
