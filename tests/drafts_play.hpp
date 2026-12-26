// A play of requests for `drafts_diff.cpp` and `guesses_diff.cpp`, and what `step_locked_tp4` does with several slots,
// written again line by line around the functions of the C++.
#pragma once
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_spec.hpp"
#include "ds41_tage_ras.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
namespace adapt = ds41::adapt_blk;
using Budget = ds41::GlobalScoredPrefixBudget;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
int below(int n) { return int(rng() % uint64_t(n)); }
float some() { return float(rng() >> 40) / float(1 << 24); }
uint32_t bits(float value) { uint32_t out; std::memcpy(&out, &value, 4); return out; }

struct Request {
    Words text;
    std::shared_ptr<ds41::pld::PromptLookup> index = std::make_shared<ds41::pld::PromptLookup>();
    adapt::RunScore score;
    ds41::AdaptiveWideCopyPolicy copies;
    float temperature = 0;
    int next_pos = 0, left = 0, last_accepted = 0;
    // What is certain without the drafter: what the tables say once they know the whole text, or else this list.
    std::shared_ptr<ds41::tage_ras::TageRasPredictor> tables;
    size_t learnt = 0;
    Words certain;
    // How its text goes on: `kinds` kinds of tokens, and so often a part of the text again.
    int kinds = 5, again = 50, right = 80;
    size_t from = 0, copying = 0;
};

// One slot of a pass: `SpecDecodeSlot`.
struct Slot {
    int k = 0, neural = -1, matched = 0, drafted = 0;
    bool copy = false;
    ds41::pld::PldResult is;
    Words told; // the drafts that are certain
    float survival[8]{};
    int survivals = 0;
};
struct Limits { int places, rows, heads; };

struct Pass {
    bool near = false;
    size_t play;
    std::vector<Slot> planned;
    std::vector<int> counts, finer; // the shares, and what they would be if the C++ counted in doubles
    bool tied = false;              // whether two shares are as good as each other, as far as floats or the port can tell
    std::vector<std::vector<float>> chances;
};

uint32_t next_token(Request& r) {
    if (r.copying == 0 && !r.text.empty() && below(100) < r.again) {
        r.from = below(4) ? r.text.size() - 1 - size_t(below(int(std::min<size_t>(r.text.size(), 300))))
                          : size_t(below(int(r.text.size())));
        r.copying = 1 + size_t(below(40));
    }
    if (r.copying) { --r.copying; return r.text[r.from++]; }
    return uint32_t(below(r.kinds));
}

void put(Words& in, const Words& list) {
    in.push_back(uint32_t(list.size()));
    in.insert(in.end(), list.begin(), list.end());
}

// 2658 to 2690: what the tables say about up to `most` tokens.
Words certain(Request& r, int most) {
    if (most <= 0 || r.temperature > 0) return {};
    if (!r.tables) {
        const size_t count = std::min(r.certain.size(), size_t(most));
        return count < 4 ? Words{} : Words(r.certain.begin(), r.certain.begin() + long(count));
    }
    if (r.learnt < r.text.size()) return {};
    const auto told = r.tables->query_draft(0, most, r.temperature);
    if (!told.bypass_dspark || told.length < 2) return {};
    return Words(told.tokens, told.tokens + told.length);
}

bool near = false; // whether the last `plan` had a mean run next to a bound

// 12_step_tp4.cuh, 2044 to 2745.
std::vector<Slot> plan(std::vector<Request>& all, const std::vector<int>& who, const Limits& limits, uint64_t steps) {
    const int active = int(who.size());
    const int base = 5, draft_max = 7;
    std::vector<int> caps(who.size(), base);
    for (size_t i = 0; i < who.size() && who.size() <= 2; ++i)
        if (all[size_t(who[i])].last_accepted >= base) caps[i] = draft_max;
    const bool alone = active == 1; // 2104, 2195
    const int b18 = alone ? draft_max : Budget::max_proposals_per_slot(active, Budget::kPolicyScored);
    for (int& cap : caps) cap = std::min(cap, b18);
    int verify_limit = std::min(192, limits.rows);
    const bool wide = active >= adapt::kWideMinBatch;
    const adapt::StepLimits step{active, std::min(base, b18), draft_max, 3, verify_limit,
                                 std::min(limits.rows, limits.heads)};
    const auto score = [&](int i) { return all[size_t(who[size_t(i)])].score.value; };
    double mean = 0;
    near = false;
    for (int i = 0; i < active; ++i) {
        mean += double(score(i)) / active;
        near |= active > 1 && !wide && std::fabs(score(i) - 3.0) < 3e-4;
    }
    near |= wide && active <= 16 && std::min(std::fabs(mean - 3.0), std::fabs(mean - 1.8)) < 3e-4;
    const int block = alone ? 3 : adapt::plan_depths(step, score, caps.data());
    if (active > 16) {
        verify_limit = std::min(verify_limit, std::min(Budget::kVerifyRows, std::max(active, 192)));
        const int rows = ds41::conc_unify::resolve_conc_b18_row_cap(active, true,
                                                                    Budget::row_budget(active, Budget::kPolicyScored));
        const int limit = std::min(verify_limit, rows);
        for (int i = 0; i < active; ++i)
            caps[size_t(i)] = Budget::predraft_slot_cap(active, i, caps[size_t(i)], limit, steps);
    }
    std::vector<ds41::predraft_p27d::PreDraftSlotInput> inputs;
    for (size_t i = 0; i < who.size(); ++i) {
        const Request& r = all[size_t(who[i])];
        ds41::predraft_p27d::PreDraftSlotInput pin{};
        pin.next_pos = r.next_pos, pin.max_model_len = limits.places;
        pin.remaining_tokens = r.left, pin.max_tokens = r.left, pin.base_k_cap = caps[i];
        inputs.push_back(pin);
    }
    ds41::predraft_p27d::PreDraftCompactionPlan compact;
    const int deepest_cap = *std::max_element(caps.begin(), caps.end());
    ds41::predraft_p27d::compute_predraft_compaction_plan(inputs.data(), active, deepest_cap, true, false, false, block,
                                                          {}, compact);
    std::vector<Slot> slots;
    int rows = 0, reserved = 0, neural = 0, deepest = 0;
    if (wide) for (const int32_t k : compact.effective_k_cap) reserved += k + 1;
    for (size_t i = 0; i < who.size(); ++i) {
        Request& r = all[size_t(who[i])];
        const int max_k_pos = std::max(0, limits.places - 1 - r.next_pos), max_k_gen = std::max(0, r.left - 1);
        int k = compact.effective_k_cap[i];
        const int room = verify_limit - rows - int(who.size() - i);
        if (wide) reserved -= k + 1;
        k = std::min(k, room);
        Slot slot;
        slot.k = k;
        if (k > 0) {
            const int may = std::min(max_k_pos, max_k_gen);
            const int query = alone ? std::min(may, std::min(8, room))
                : wide ? std::min(may, adapt::copy_cap(k, verify_limit, rows, reserved)) : k;
            const auto found = r.index->propose(std::max(k, query));
            if (found.count >= 2) {
                const auto is = r.copies.choose(found.count, r.next_pos, found.match_len, std::max(k, query));
                if (is.copy_len >= 2) {
                    slot.k = std::min<int>(found.count, is.copy_len);
                    slot.copy = true, slot.is = found, slot.matched = found.match_len;
                }
            }
            if (!slot.copy) slot.told = certain(r, k);
            if (!slot.told.empty()) slot.k = int(slot.told.size());
        }
        if (slot.k > 0 && !slot.copy && slot.told.empty()) slot.neural = neural++, deepest = std::max(deepest, slot.k);
        rows += slot.k + 1;
        slots.push_back(slot);
    }
    if (neural) {
        const int cap = std::min(std::min(8, std::max(1, limits.heads)), std::min(limits.rows, 512) / neural);
        for (Slot& slot : slots) {
            if (slot.neural < 0) continue;
            slot.k = std::min(slot.k, std::max(0, cap));
            if (cap <= 0) slot.neural = -1;
        }
    }
    for (Slot& slot : slots) slot.drafted = slot.k;
    return slots;
}

int deepest_of(const std::vector<Slot>& slots) {
    int most = 0;
    for (const Slot& slot : slots) if (slot.neural >= 0) most = std::max(most, slot.k);
    return most;
}

// `accept_probability` in doubles. `1 - 1e-4f` and what is taken from it have few digits left as floats.
double accepted_with(float pi, float sure, float temperature, int depth) {
    if (!(std::isfinite(pi) && pi >= 0) || !(std::isfinite(sure) && sure >= 0))
        return ds41::profiled_budget::accept_probability(pi, sure, temperature, depth);
    static const double weights[3][4] = {
        {-0.409, 0.518, 0.544, 0.180}, {-0.606, 0.572, 0.458, -0.155}, {-0.256, 0.760, 0.416, -0.065}};
    const double* w = weights[temperature <= 0 ? 0 : temperature < 0.85f ? 1 : 2];
    const auto logit = [](double p) {
        const double q = std::max(1e-4, std::min(p, 1 - 1e-4));
        return std::log(q / (1 - q));
    };
    return 1 / (1 + std::exp(-(w[0] + w[1] * logit(pi) + w[2] * logit(sure) + (depth == 0 ? w[3] : 0))));
}

// A setting of the cost table as it is written: a float has it only nearly.
double written(float x) { return std::round(double(x) * 1000) / 1000; }

// `CostTable::step_ms` in doubles, for up to 192 rows and the default table without `wide`. `drafter` is what
// `overhead_per_draft_ms` adds for all slots together.
double time_in_doubles(const ds41::profiled_budget::CostTable& cost, int rows, int slots, double drafter, double mean) {
    using namespace ds41::profiled_budget;
    const int m = std::max(1, std::min(rows, kKnotRows.back())), c = std::max(2, std::min(slots, kAnchorConc.back()));
    size_t k = 1, a = 1;
    while (k + 1 < kKnotRows.size() && m > kKnotRows[k]) ++k;
    while (a + 1 < kAnchorConc.size() && c > kAnchorConc[a]) ++a;
    const double along = double(m - kKnotRows[k - 1]) / (kKnotRows[k] - kKnotRows[k - 1]);
    const double across = double(c - kAnchorConc[a - 1]) / (kAnchorConc[a] - kAnchorConc[a - 1]);
    const auto at = [&](size_t line) {
        return written(cost.ms[line][k - 1]) + along * (written(cost.ms[line][k]) - written(cost.ms[line][k - 1]));
    };
    const double more = rows > kKnotRows.back() ? written(cost.tail_ms_per_row) * (rows - kKnotRows.back()) : 0;
    return at(a - 1) + across * (at(a) - at(a - 1)) + more + written(cost.overhead_ms) + drafter
           + written(cost.ctx_ms_per_1k) * std::min(mean, double(cost.ctx_max_tokens)) / 1000;
}

// How near the nearest choice of the last `plan_in_doubles` was to a tie. Below 1 the port may choose the other one, since
// it counts in whole numbers: a pass in units of 10 ns, where it leaves out less than one unit twice, and a chance in parts
// of 2^30.
constexpr double kUnits = 2e-5, kParts = 1e-7;
double nearest = INFINITY;

// `profiled_budget::plan` once more, in doubles.
std::vector<int> plan_in_doubles(const std::vector<std::vector<double>>& chances, int deepest, int rows_most,
                                 double mean, double drafter, uint64_t epoch, const ds41::profiled_budget::CostTable& cost) {
    const int slots = int(chances.size()), first = int(epoch % uint64_t(slots));
    int available = slots;
    for (const auto& list : chances) available += std::min(int(list.size()), deepest);
    const int cap = std::max(slots, std::min({available, rows_most, ds41::profiled_budget::kExtMaxRows}));
    std::vector<int> now(chances.size(), 0), best = now;
    std::vector<double> before(chances.size(), 1.0);
    double expected = slots, most = slots, time = time_in_doubles(cost, slots, slots, drafter, mean);
    nearest = INFINITY;
    for (int rows = slots + 1; rows <= cap; ++rows) {
        int win = -1;
        double with = 0;
        for (int i = 0; i < slots; ++i) {
            const size_t at = size_t((i + first) % slots);
            if (now[at] >= deepest || now[at] >= int(chances[at].size())) continue;
            const double p = std::max(0.0, std::min(chances[at][size_t(now[at])], before[at]));
            if (win < 0 || p > with || (p == with && now[at] < now[size_t(win)])) win = int(at), with = p;
        }
        if (win < 0 || with <= 0) break;
        ++now[size_t(win)], before[size_t(win)] = with, expected += with;
        if (!ds41::profiled_budget::feasible_rows_ext(rows, cap)) continue;
        const double ms = time_in_doubles(cost, rows, slots, drafter, mean);
        nearest = std::min(nearest, std::fabs(expected * time / (most * ms) - 1) / (kUnits / std::min(time, ms) + kParts));
        if (expected * time > most * ms) best = now, most = expected, time = ms;
    }
    return best;
}

// 12_step_tp4.cuh, 4002 to 4190. `pi` and `sure` are the drafter's numbers, and either may be empty.
Pass cut(std::vector<Request>& all, const std::vector<int>& who, std::vector<Slot>& slots, const std::vector<float>& pi,
         const std::vector<float>& sure, const Limits& limits, uint64_t epoch) {
    Pass pass;
    pass.planned = slots, pass.near = near;
    if (who.size() == 1) { // all are checked
        pass.counts = pass.finer = {slots[0].k};
        return pass;
    }
    const bool wide = int(who.size()) >= adapt::kWideMinBatch;
    const int deepest = deepest_of(slots);
    int neural = 0, drafting = 0, most = 0;
    double places = 0;
    std::vector<std::vector<double>> finer;
    for (size_t i = 0; i < slots.size(); ++i) {
        Slot& slot = slots[i];
        const Request& r = all[size_t(who[i])];
        std::vector<float> all_right;
        std::vector<double> fine;
        float cum = 1;
        double both = 1;
        const size_t from = size_t(std::max(0, slot.neural)) * size_t(deepest);
        const bool conf = slot.neural >= 0 && !sure.empty() && sure[from] >= 0.0f;
        for (int j = 0; j < slot.k; ++j) {
            if (slot.neural >= 0) {
                cum *= ds41::profiled_budget::accept_probability(
                    pi.empty() ? -1.0f : pi[from + size_t(j)], conf ? sure[from + size_t(j)] : -1.0f, r.temperature, j);
                both *= accepted_with(pi.empty() ? -1.0f : pi[from + size_t(j)], conf ? sure[from + size_t(j)] : -1.0f,
                                      r.temperature, j);
            } else {
                cum = wide ? std::min(cum, adapt::copy_survival(j + 1, slot.matched, r.copies.km_survival(j + 1),
                                                                r.copies.history_size())) : cum * 0.99f;
                both = wide ? double(cum) : both * 0.99;
            }
            all_right.push_back(cum), fine.push_back(both);
            if (slot.neural >= 0) slot.survival[slot.survivals++] = cum;
        }
        neural += slot.neural >= 0, drafting += slot.k > 0, most = std::max(most, slot.k);
        places += r.next_pos;
        pass.chances.push_back(all_right), finer.push_back(fine);
    }
    ds41::profiled_budget::CostTable cost;
    double drafter = 0;
    if (drafting) {
        using ds41::predraft_p27d::resolve_dspark_body_blk;
        const int blk = neural ? resolve_dspark_body_blk(neural, deepest, false, 3, limits.rows) : 0;
        const float part = float(std::min(neural, drafting)) / float(drafting);
        drafter = written(cost.overhead_per_draft_ms) * std::min(neural, drafting) * (blk > 0 ? blk / 5.0 : 1);
        cost.overhead_per_draft_ms *= part * adapt::draft_cost_scale(blk, true);
    }
    const int cap = std::min(std::min(std::min(192, limits.rows), std::max(192, int(who.size()))), 192);
    const float mean = float(places / double(who.size()));
    pass.counts = ds41::profiled_budget::plan(pass.chances, most, cap, mean, epoch, cost).drafts;
    pass.finer = plan_in_doubles(finer, most, cap, places / double(who.size()), drafter, epoch, cost);
    // The worst draft that is checked and the best one that isn't may be as good as each other too. Two that are the same
    // number are so only for the C++ if one is a copy: 2/3 of 3/4 isn't quite a half in whole numbers.
    double last = 1, next = 0;
    bool copied = false;
    for (int turn = 0; turn < 2; ++turn)
        for (size_t i = 0; i < finer.size(); ++i) {
            double p = 1;
            for (int j = 0; j < int(finer[i].size()) && j <= pass.finer[i]; ++j) {
                p = std::max(0.0, std::min(finer[i][size_t(j)], p));
                if (turn == 0) j < pass.finer[i] ? last = std::min(last, p) : next = std::max(next, p);
                else copied |= slots[i].neural < 0 && p == (j < pass.finer[i] ? last : next);
            }
        }
    if (last != next || (copied && next > 0)) nearest = std::min(nearest, std::fabs(last - next) / kParts);
    pass.tied = nearest < 1 || pass.finer != pass.counts;
    return pass;
}
} // namespace
