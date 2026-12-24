// A play of requests for `drafts_diff.cpp` and `guesses_diff.cpp`, and what `step_locked_tp4` does with several slots,
// written again line by line around the functions of the C++.
#pragma once
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_spec.hpp"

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
    // How its text goes on: `kinds` kinds of tokens, and so often a part of the text again.
    int kinds = 5, again = 50, right = 80;
    size_t from = 0, copying = 0;
};

// One slot of a pass: `SpecDecodeSlot`.
struct Slot {
    int k = 0, neural = -1, matched = 0, drafted = 0;
    bool copy = false;
    ds41::pld::PldResult is;
    float survival[8]{};
    int survivals = 0;
};
struct Limits { int places, rows, heads; };

struct Pass {
    bool near = false;
    size_t play;
    std::vector<Slot> planned;
    std::vector<int> counts;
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
        const Request& r = all[size_t(who[i])];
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
        }
        if (slot.k > 0 && !slot.copy) slot.neural = neural++, deepest = std::max(deepest, slot.k);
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

// 12_step_tp4.cuh, 4002 to 4190. `pi` and `sure` are the drafter's numbers, and either may be empty.
Pass cut(std::vector<Request>& all, const std::vector<int>& who, std::vector<Slot>& slots, const std::vector<float>& pi,
         const std::vector<float>& sure, const Limits& limits, uint64_t epoch) {
    Pass pass;
    pass.planned = slots, pass.near = near;
    if (who.size() == 1) { // all are checked
        pass.counts = {slots[0].k};
        return pass;
    }
    const bool wide = int(who.size()) >= adapt::kWideMinBatch;
    const int deepest = deepest_of(slots);
    int neural = 0, drafting = 0, most = 0;
    double places = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        Slot& slot = slots[i];
        const Request& r = all[size_t(who[i])];
        std::vector<float> all_right;
        float cum = 1;
        const size_t from = size_t(std::max(0, slot.neural)) * size_t(deepest);
        const bool conf = slot.neural >= 0 && !sure.empty() && sure[from] >= 0.0f;
        for (int j = 0; j < slot.k; ++j) {
            if (slot.neural >= 0) {
                cum *= ds41::profiled_budget::accept_probability(
                    pi.empty() ? -1.0f : pi[from + size_t(j)], conf ? sure[from + size_t(j)] : -1.0f, r.temperature, j);
            } else {
                cum = wide ? std::min(cum, adapt::copy_survival(j + 1, slot.matched, r.copies.km_survival(j + 1),
                                                                r.copies.history_size())) : cum * 0.99f;
            }
            all_right.push_back(cum);
            if (slot.neural >= 0) slot.survival[slot.survivals++] = cum;
        }
        neural += slot.neural >= 0, drafting += slot.k > 0, most = std::max(most, slot.k);
        places += r.next_pos;
        pass.chances.push_back(all_right);
    }
    ds41::profiled_budget::CostTable cost;
    if (drafting) {
        using ds41::predraft_p27d::resolve_dspark_body_blk;
        const int blk = neural ? resolve_dspark_body_blk(neural, deepest, false, 3, limits.rows) : 0;
        const float part = float(std::min(neural, drafting)) / float(drafting);
        cost.overhead_per_draft_ms *= part * adapt::draft_cost_scale(blk, true);
    }
    const int cap = std::min(std::min(std::min(192, limits.rows), std::max(192, int(who.size()))), 192);
    const float mean = float(places / double(who.size()));
    pass.counts = ds41::profiled_budget::plan(pass.chances, most, cap, mean, epoch, cost).drafts;
    return pass;
}
} // namespace
