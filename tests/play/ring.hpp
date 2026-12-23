// The movers of all ranks in one process, and the ring between them.

#pragma once

#include "mover.hpp"

#include <random>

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

// The four movers, and the ring between them. All get the same orders, but only rank 0 is asked for experts.
struct Ring {
    std::vector<Mover> ranks;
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
    // Rank 0's answer.
    List obey(const List &order) {
        const int count = !order.empty() && order[0] == kExperts ? 1 : kRanks;
        std::vector<u64> sums;
        for (int rank = 0; rank < count; ++rank) add(sums, tried(rank, [&] { return ranks[rank].obey(order); }), rank);
        while (!sums.empty()) {
            std::vector<u64> next;
            for (int rank = 0; rank < count; ++rank) add(next, tried(rank, [&] { return ranks[rank].hear(sums); }),
                rank);
            sums = next;
        }
        for (int rank = 1; rank < count; ++rank) fail_unless(ranks[rank].answer()[0] == ranks[0].answer()[0],
            "two ranks answer in other ways");
        return ranks[0].answer();
    }

private:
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
