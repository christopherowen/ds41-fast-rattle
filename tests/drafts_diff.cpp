// Compares `drafts` with the C++ that it replaces, by way of the program `drafts_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/drafts_diff.cpp -o drafts_diff && ./drafts_diff PLAYS SEED ./drafts_run
//
// A play is some hundreds of passes with 1 to 64 slots, whose requests keep what they learn. The functions are the C++
// itself: `plan_depths`, `predraft_slot_cap`, `compute_predraft_compaction_plan`, `copy_cap`, `PromptLookup`,
// `AdaptiveWideCopyPolicy`, `accept_probability`, `copy_survival`, `profiled_budget::plan`, `RunScore` and
// `StaticSpecCostTable`. What `step_locked_tp4` does between them is written here again, line by line, for the settings
// that it has without any switch. The C++ counts in floats, so a tie may be broken another way: a play ends for the
// comparison where that happens, and it is counted. A tie is a copy of another length, another share of the rows, or
// another depth where the mean run is within 0.0003 of a bound, as the means are up to 0.00014 apart. Where the drafter
// gives no number for a slot, its chance is 0 here, as in `drafts`: the C++ uses an older estimate there.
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
    std::unique_ptr<ds41::pld::PromptLookup> index = std::make_unique<ds41::pld::PromptLookup>();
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

void begin(Words& in, std::vector<Request>& all, size_t slot, const Limits& limits) {
    Request r;
    r.temperature = below(2) ? 0.0f : below(2) ? 0.6f : 1.0f;
    const int kinds[] = {2, 5, 50, 5000};
    r.kinds = kinds[below(4)], r.again = below(100), r.right = 30 + below(71);
    for (int left = below(5) ? below(400) : below(4); left; --left) r.text.push_back(next_token(r));
    r.next_pos = below(30) ? int(r.text.size()) + (below(3) ? 0 : below(limits.places)) : 0;
    r.left = below(4) ? 1 + below(400) : 1 + below(10);
    r.index->append_batch(reinterpret_cast<const int32_t*>(r.text.data()), r.text.size());
    in.insert(in.end(), {1, uint32_t(slot), bits(r.temperature), uint32_t(r.next_pos), uint32_t(r.left)});
    put(in, r.text);
    all[slot] = std::move(r);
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

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t plays = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    std::vector<Pass> passes;
    size_t requests = 0;
    for (size_t play = 0; play < plays; ++play) {
        const int many = below(3) ? 2 + below(15) : 2 + below(63);
        const int places[] = {600, 4096, 32768, 1 << 20};
        const int rows[] = {64, 100, 192, 512, 4096}, heads[] = {0, 48, 64, 192, 1024};
        const Limits limits{places[below(4)], rows[below(3) ? 4 : below(5)], heads[below(3) ? 4 : below(5)]};
        std::vector<Request> all(size_t(std::min(many, limits.rows)));
        in.insert(in.end(), {0, uint32_t(limits.places), uint32_t(limits.rows), uint32_t(limits.heads)});
        for (size_t slot = 0; slot < all.size(); ++slot) begin(in, all, slot, limits), ++requests;
        uint64_t steps = below(4) ? uint64_t(below(1000)) : rng() >> 33;
        uint64_t epoch = uint64_t(below(1000));
        for (int left = 100 + below(300); left; --left) {
            std::vector<int> who;
            const int often = below(5) ? 100 : 30 + below(70);
            for (int slot = 0; slot < int(all.size()); ++slot) if (below(100) < often) who.push_back(slot);
            if (below(20) == 0) who.resize(std::min<size_t>(1, who.size())); // the others wait
            if (who.empty()) continue;
            ++steps, ++epoch;
            in.insert(in.end(), {2, uint32_t(steps), uint32_t(who.size())});
            in.insert(in.end(), who.begin(), who.end());
            std::vector<Slot> slots = plan(all, who, limits, steps);
            const int deepest = deepest_of(slots);
            std::vector<float> pi, sure;
            const int numbers = below(10);
            for (const Slot& slot : slots) {
                if (slot.neural < 0) continue;
                const Request& r = all[size_t(who[size_t(&slot - slots.data())])];
                const bool none = below(100) == 0;
                for (int j = 0; j < deepest; ++j) {
                    const float p = below(100) < r.right ? 1 - some() * some() * 0.3f : some();
                    sure.push_back(none ? below(2) ? -1.0f : NAN : below(200) ? p : below(3) ? some() * 1e-5f : 1.0f);
                    const float near = std::min(1.0f, std::max(0.0f, p + (some() - 0.5f) * 0.3f));
                    pi.push_back(below(50) ? near : below(2) ? some() : NAN);
                }
            }
            if (numbers < 2) pi.clear();
            if (numbers == 2) sure.clear();
            in.insert(in.end(), {3, uint32_t(epoch)});
            Words pi_bits, sure_bits;
            for (const float p : pi) pi_bits.push_back(bits(p));
            for (const float p : sure) sure_bits.push_back(bits(p));
            put(in, pi_bits), put(in, sure_bits);
            Pass pass = cut(all, who, slots, pi, sure, limits, epoch);
            pass.play = play;
            for (size_t i = 0; i < who.size(); ++i) {
                Request& r = all[size_t(who[i])];
                Slot& slot = slots[i];
                slot.k = std::min(slot.k, pass.counts[i]);
                const int base_pos = r.next_pos;
                Words tokens;
                int accepted = 0;
                const bool fails = below(300) == 0; // a pass that gives this request nothing
                while (!fails) {
                    const uint32_t token = next_token(r);
                    r.text.push_back(token), tokens.push_back(token);
                    const bool same = accepted < slot.k &&
                        (slot.copy ? uint32_t(slot.is.tokens[accepted]) == token : below(100) < r.right);
                    if (!same || int(tokens.size()) >= r.left) { accepted += same; break; }
                    ++accepted;
                }
                const int emitted = int(tokens.size());
                // Rows that weren't its drafts: tokens of the text that followed the drafter's, and branches.
                const int after = below(4) ? 0 : below(5), branches = below(4) ? 0 : below(5);
                for (const uint32_t token : tokens) r.index->append(int32_t(token));
                // 5691 to 5782
                r.last_accepted = slot.k > 0 && emitted > 0 ? accepted : 0;
                if (slot.neural >= 0 && slot.survivals > 0 && emitted > 0)
                    r.score.observe(slot.survival, slot.survivals, slot.k, std::min(accepted, slot.k));
                if (slot.k > 0 && emitted > 0) {
                    if (slot.copy) r.copies.observe_wide(slot.k, accepted);
                    else r.copies.observe_narrow(
                        emitted, ds41::StaticSpecCostTable{}.step_ms(slot.k + 1 + after, branches, base_pos));
                }
                r.next_pos += emitted, r.left -= emitted;
                in.insert(in.end(), {4, uint32_t(i), uint32_t(slot.k), uint32_t(accepted),
                                     uint32_t(1750 * after + 1200 * branches)});
                put(in, tokens);
            }
            passes.push_back(std::move(pass));
            for (const int slot : who)
                if (all[size_t(slot)].left <= 0 || all[size_t(slot)].next_pos >= limits.places)
                    begin(in, all, size_t(slot), limits), ++requests;
        }
    }
    const std::string name = "/tmp/drafts_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(1);
    size_t have = 0, at = 0;
    while (const size_t more = std::fread(got.data() + have, 4, got.size() - have, program))
        if ((have += more) == got.size()) got.resize(2 * have);
    got.resize(have);
    const int status = pclose(program);
    std::remove(name.c_str());

    // For each slot: 0, 1 for the drafter or 2 for a copy, how many, and how many tokens were the same. Then for each
    // how many are checked, and its eight chances.
    size_t wrong = status != 0, slots = 0, copies = 0, drafts = 0, checked = 0;
    size_t compared = 0, alone = 0, others = 0, skipped = 0;
    size_t lost = size_t(-1);
    double off = 0;
    for (const Pass& pass : passes) {
        const size_t many = pass.planned.size();
        const size_t words = many == 1 ? 3 : 12;
        if (at + words * many > got.size()) { ++wrong; break; }
        const uint32_t* sources = got.data() + at;
        const uint32_t* counts = sources + 3 * many;
        const uint32_t* chances = counts + many;
        at += words * many;
        if (pass.play == lost) { ++skipped; continue; }
        ++compared, slots += many, alone += many == 1;
        for (size_t i = 0; i < many; ++i) {
            const Slot& slot = pass.planned[i];
            const uint32_t kind = slot.k == 0 ? 0 : slot.copy ? 2 : 1;
            copies += kind == 2, drafts += size_t(slot.k), checked += size_t(pass.counts[i]);
            const bool same = sources[3 * i] == kind && int(sources[3 * i + 1]) == slot.k
                && (kind != 2 || int(sources[3 * i + 2]) == slot.matched);
            if (!same) {
                const bool tie = slot.copy || sources[3 * i] == 2 || pass.near;
                lost = pass.play;
                (tie ? others : wrong)++;
                if (wrong && wrong < 6)
                    std::printf("pass %zu, slot %zu of %zu: %u with %u, not %u with %d\n", compared, i, many,
                                sources[3 * i], sources[3 * i + 1], kind, slot.k);
                break;
            }
            if (many == 1) continue;
            for (size_t j = 0; j < pass.chances[i].size(); ++j)
                off = std::max(off, std::fabs(chances[8 * i + j] / 1073741824.0 - double(pass.chances[i][j])));
            for (size_t j = pass.chances[i].size(); j < 8; ++j) wrong += chances[8 * i + j] != 0;
        }
        if (lost == pass.play) continue;
        for (size_t i = 0; i < many && many > 1; ++i) {
            if (int(counts[i]) == pass.counts[i]) continue;
            lost = pass.play, ++others;
            break;
        }
    }
    wrong += at != got.size();
    wrong += off > 5e-5; // a single chance of the C++ is up to 2.3e-5 from its own formula, see chances_diff.cpp
    std::printf("%zu requests, %zu passes, %zu of them compared, %zu with one slot; %zu slots, %zu copies, "
                "%zu drafts, %zu checked; chances off by %.1e at most; %zu plays with another choice, %zu passes "
                "after it; exit %d: %zu wrong\n",
                requests, passes.size(), compared, alone, slots, copies, drafts, checked, off, others, skipped,
                status, wrong);
    return wrong != 0;
}
