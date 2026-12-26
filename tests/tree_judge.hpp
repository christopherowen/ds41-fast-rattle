// What the C++ thinks of a tree of drafts, for `branch_diff.cpp` and `guesses_diff.cpp`.
//
// The C++ counts in floats, and the port in whole numbers of 2^-30. So where two trees are as good as each other, the two
// may choose differently.
#pragma once
#include "ds41_c1_routing_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr double nearly = 2e-6; // so many tokens are as good as none

// A tree: `k` drafts, and a branch of `after` + 1 tokens behind `at` drafts, or none if `at` is -1.
struct Tree {
    int k = 0, at = -1, rank = 1, after = 0;
    bool operator==(const Tree& b) const {
        return k == b.k && at == b.at && (at < 0 || (rank == b.rank && after == b.after));
    }
};

Tree of(const ds41::routing::Plan& p) {
    return p.F ? Tree{p.K, p.fork_depth[0], p.fork_rank[0], p.fork_len[0] - 1} : Tree{p.K, -1, 1, 0};
}

struct Judge {
    const ds41::routing::Planner& plan;
    const ds41::routing::History& history;
    double pace; // what a microsecond is worth in tokens

    int64_t time(const Tree& t, const int* after) const {
        ds41::routing::Union all{};
        const auto& cost = plan.cost_v2;
        for (int j = 0; j <= t.k; ++j) all.add(plan.chain[j]);
        if (t.at >= 0) {
            all.add(plan.alt[2 * t.at + t.rank - 1], true);
            for (int c = 0; after && c < t.after; ++c) all.add(history.find(after[c]));
        }
        return cost.step_us(t.k, t.at >= 0, t.at >= 0 ? t.after : 0, plan.kv_delta_us,
                            std::llround(plan.us_per_expert
                                         * all.correction(cost.sibling_ms * 1000 / plan.us_per_expert)));
    }
    double tokens(const Tree& t, const float* hits) const {
        double reach = 1, sum = 1;
        for (int j = 0; j < t.k; ++j) {
            if (j == t.at) {
                double hit = reach * (t.rank == 1 ? plan.second[j] : plan.third[j]);
                sum += hit;
                for (int c = 0; c < t.after; ++c) sum += hit *= std::min(1.0f, std::max(0.0f, hits[c]));
            }
            sum += reach *= plan.primary[j];
        }
        return sum;
    }
    // What a tree brings after its time is paid.
    double worth(const Tree& t, const int* after, const float* hits, int more_us = 0) const {
        return tokens(t, hits) - pace * double(time(t, after) + more_us);
    }
    // The most that a branch behind `at` drafts could bring with `more` tokens that are certain.
    double hoped(int at, int more, int more_us) const {
        const float sure[2] = {1, 1};
        double best = -1e9;
        for (int k = at + 1; k + 1 + more <= 7 && k <= plan.available; ++k)
            best = std::max(best, worth({k, at, 1, more}, nullptr, sure, more_us));
        return best;
    }
    // Whether a tree is as good as the best one. `more` known tokens follow the second token behind `at` drafts.
    bool tied(int at = -1, int more = 0, const int* after = nullptr, const float* hits = nullptr) const {
        double best = -1e9, next = -1e9;
        const auto see = [&](const Tree& t) {
            const double is = worth(t, after, hits);
            if (is > best) next = best, best = is;
            else next = std::max(next, is);
        };
        for (int k = std::min(1, plan.available); k <= std::min(7, plan.available); ++k) {
            see({k, -1, 1, 0});
            for (int j = 0; plan.budget.forks && j < k && k < 7; ++j) {
                if (plan.second[j] > 0) see({k, j, 1, 0});
                if (plan.third[j] > 0) see({k, j, 2, 0});
                for (int c = 1; j == at && c <= more && k + 1 + c <= 7; ++c)
                    if (plan.second[j] > 0) see({k, j, 1, c});
            }
        }
        return best - next <= nearly;
    }
    // Whether another question is as good as the best one, or as none. The first place has `ready` tokens already.
    bool asks_tied(int ready, const Tree& now) const {
        double best = worth(now, nullptr, nullptr), next = -1e9, reach = 1;
        const auto see = [&](double is) {
            if (is > best) next = best, best = is;
            else next = std::max(next, is);
        };
        bool close = false;
        for (int j = 0; j + 1 < plan.available; ++j) {
            const double hit = reach * plan.second[j];
            reach *= plan.primary[j];
            const float least = ds41::ytree_p28a::YTreeForkContConfig{}.min_trigger_ev;
            close |= std::fabs(hit - least) <= nearly;
            if (hit <= least) continue;
            const int most = std::min(2, plan.available - 1 - j);
            for (int c = 1; c <= most; ++c) {
                if (j == 0 && c <= ready) see(hoped(j, c, 0));
                if (j > 0 || most > ready) see(hoped(j, c, 80));
            }
        }
        return close || best - next <= nearly;
    }
};
} // namespace
