// Compares `guesses` with the C++ that it replaces, by way of the program `guesses_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/guesses_diff.cpp -o guesses_diff
//   ./guesses_diff PLAYS SEED ./guesses_run
//
// A play is some hundreds of passes with up to 64 requests that come and go, and often with one or two. The functions
// are the C++ itself, called in the order of `step_locked_tp4`; `drafts_play.hpp` has what it does with several slots.
// Compared are the drafter's orders and the drafts of each pass. What has no counterpart in the C++ is by its
// definition: a slot that can't draft, a token that is missing, an answer of the wrong size, and a request that goes or
// comes between the drafter's answer and the pass. As in `drafts_diff.cpp`, a play ends for the comparison at a tie.
#include "drafts_play.hpp"

#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_oco_sam_hfd.hpp"

namespace {
constexpr uint32_t kNone = 0xffffffffu;
const ds41::c1::C1AdaptConfig config{};
const ds41::c1::TreeCostV2Config prices{};
const ds41::c1::TreeCostV2Config costs = ds41::c1::TreeCostV2Config::from_env();
const ds41::StaticSpecCostTable times{};
size_t planned = 0, shorter = 0, eights = 0, instead = 0, kept = 0, longs = 0, rounded = 0, branches = 0, won = 0;

// What a request has beside its `Request`.
struct More {
    uint32_t id = 0;
    bool there = false, can = true;
    // The drafter finds its own tokens likely, but isn't sure of them. Then trees and lines have other depths.
    bool modest = false;
    float top_p = 1;
    int top_k = 0;
    ds41::c1::C1AdaptiveDepthState c1;
    ds41::gumbel_top8::WrongPathReuseState miss;
    ds41::c1::TreeRenewalState earned;
    // What the tree of this pass has, or -1 if none was planned, and the drafts before its branch.
    int depth = -1, before = -1;
    uint32_t other = kNone;
    double emit = 1, ms = 0;
};

struct Want {
    size_t play;
    bool near;
    Words order; // empty for `ready`
    std::vector<Words> drafts;
    Words tries; // for each writer the depth and the token of its branch
};

std::string show(const Words& list) {
    std::string all = " [";
    for (const uint32_t one : list) all += (all.size() > 2 ? " " : "") + std::to_string(one);
    return all + "]";
}

int extra_us(const Request& r) { return int(times.floor_us(r.next_pos) - times.floor_us(0)); }

// 2126 to 2175, and 2413 to 2510: the source of the only request's drafts.
std::vector<Slot> plan_alone(const Request& r, const More& m, const Limits& limits) {
    const int pos = std::max(0, limits.places - 1 - r.next_pos), gen = std::max(0, r.left - 1);
    const int hard = std::min({8, pos, gen, std::max(0, limits.rows - 1), std::max(0, limits.heads)});
    const double ms = extra_us(r) * 0.001;
    const int depth = m.c1.select_neural_width(config, prices, 5, hard, ms, times.draft_per_k_ms);
    const auto time = [&](int drafts) { return m.c1.modeled_primary_ms(prices, drafts, ms); };
    near = std::fabs(m.c1.neural_surv.expected_emit(8, 0.8, 2) / (time(8) + 0.25)
        / (m.c1.neural_surv.expected_emit(7, 0.8, 2) / time(7)) / (m.c1.m9_tested ? 1.0 : 1.05) - 1) < 1e-6;
    Slot slot;
    const int room = std::min(192, limits.rows) - 1;
    const int k = slot.k = std::min(depth, room);
    if (k > 0 && ds41::c1::is_pld_sampler_eligible(true, ds41::bverify::SpecVerifyPolicy::Gumbel, true, r.temperature,
                                                    m.top_p, m.top_k)) {
        const auto found = r.index->propose(k);
        const auto is = m.c1.select_pld_draft(found, k, config, prices, ms, times.draft_ms(k));
        if (is.use_pld && is.chosen_k > 0)
            slot.copy = true, slot.is = found, slot.k = is.chosen_k, slot.matched = found.match_len;
        if (is.neural_rate > 0)
            near |= std::fabs(is.pld_rate / is.neural_rate / (found.count < k ? 1.05 : 1.0) - 1) < 1e-6;
    } else if (k > 0) {
        const int query = std::max(k, std::min(std::min(pos, gen), std::min(8, room)));
        const auto found = r.index->propose(query);
        if (found.count >= 2) {
            const auto is = r.copies.choose(found.count, r.next_pos, found.match_len, query);
            if (is.copy_len >= 2)
                slot.copy = true, slot.is = found, slot.k = std::min<int>(found.count, is.copy_len),
                slot.matched = found.match_len;
        }
    }
    if (slot.k > 0 && !slot.copy) slot.neural = 0;
    slot.drafted = slot.k;
    return {slot};
}

struct Heard {
    Words tokens, others;
    std::vector<float> sure, seen, likely;
};

bool tie(double a, double b) { return std::fabs(a - b) <= 2e-6 * std::max(1.0, std::fabs(a)); }

// 3867 to 3994: how many drafts of a slot stay whose tokens are the likeliest ones. `free` slots may have a branch.
int grow(const Request& r, More& m, int k, const Heard& heard, bool alone, int free) {
    using namespace ds41::c1;
    if (!(heard.sure[0] >= 0.0f)) return k;
    const double ms = extra_us(r) * 0.001;
    const bool tested = m.c1.m9_tested;
    double one[8]{}, two[8]{};
    bool other[8]{};
    for (int j = 0; j < k; ++j) {
        one[j] = heard.seen[size_t(j)], two[j] = heard.likely[size_t(2 * j)];
        other[j] = heard.others[size_t(2 * j)] != kNone && heard.others[size_t(2 * j)] != heard.tokens[size_t(j)];
    }
    const float* sure = heard.sure.data();
    const int line = alone ? select_verify_k_linear(k, sure, costs, ms, nullptr, tested, config.adapt_max_k)
                           : ds41::routing::plan_greedy_adapt_k_v2(k, sure, costs, ms);
    const double tps = m.earned.current_hurdle_tps(costs);
    OptTreePlan plan = plan_opt_tree(k, sure, one, two, other, free, 192, tps, costs, ms, nullptr, kOptTreeWeights, line);
    // Where the C++ has two depths that are as good as each other, the port may take the other one.
    double reach = 1, emit = 1, best = 1 / (costs.primary_ms(0) + ms), all = 1;
    for (int j = 1; j <= k; ++j) {
        reach *= std::isfinite(sure[j - 1]) ? std::clamp(double(sure[j - 1]), 0.0, 1.0) : 0.0, emit += reach;
        const double rate = emit / (costs.primary_ms(j) + ms), need = best * (j == 8 && alone && !tested ? 1.05 : 1.0);
        near |= tie(rate / need, 1);
        if (rate > need) best = rate;
        if (j <= line) all *= sure[j - 1];
    }
    near |= line >= 5 && tie(all, 0.4);
    if (plan.valid) {
        const double micro = tps * 0.001, value = plan.expected_emit - micro * plan.expected_ms;
        reach = emit = 1;
        double gain = 0;
        for (int j = 0; j <= std::min(k, 7); ++j) {
            if (j > 0) gain = std::max(gain, reach * plan.s[j - 1]), emit += reach *= plan.q[j - 1];
            const double rest = emit - micro * (costs.primary_ms(j) + ms);
            near |= (j != plan.k || plan.num_forks > 0) && tie(rest, value);
            if (free > 0 && j < 7)
                near |= (j != plan.k || plan.num_forks == 0) && tie(rest + gain - micro * costs.sibling_ms, value);
        }
        reach = 1;
        const int place = plan.num_forks > 0 ? plan.fork_depth[0] : -1;
        for (int j = 0; j < place; ++j) reach *= plan.q[j];
        for (int j = 0, most = place < 0 ? 0 : plan.k; j < most; ++j) {
            double at = 1;
            for (int i = 0; i < j; ++i) at *= plan.q[i];
            near |= j != place && tie(at * plan.s[j], reach * plan.s[place]);
        }
        double more = 0, longer = 1;
        const bool eight = alone && k == 8 && should_choose_linear_k8(plan.q, k, plan.expected_emit, plan.expected_ms,
                                                                      costs, ms, nullptr, tested, &more, &longer);
        near |= alone && k == 8
            && tie(more / longer / (plan.expected_emit / plan.expected_ms) / (tested ? 1 : 1.05), 1);
        if (eight) plan.k = 8, plan.num_forks = 0, plan.expected_emit = more, plan.expected_ms = longer, ++instead;
        m.depth = plan.k, m.emit = plan.expected_emit, m.ms = plan.expected_ms;
        if (plan.num_forks > 0) {
            m.before = plan.fork_depth[0], ++branches;
            m.other = heard.others[size_t(2 * m.before)];
        }
    } else {
        m.depth = std::min(k, line), m.emit = 1, m.ms = double(costs.step_us(m.depth, 0, 0, extra_us(r))) * 0.001;
    }
    ++planned, shorter += m.depth < k, eights += m.depth == 8;
    return m.depth;
}

// 3423 to 3541: how many of one slot's drafts stay.
int stay(const Request& r, More& m, int k, const Heard& heard, bool alone, int free) {
    if (k < 1) return k;
    if (r.temperature <= 0) return grow(r, m, k, heard, alone, free);
    int32_t token[8], second[8], third[8];
    double one[8], two[8], three[8];
    for (int j = 0; j < k; ++j) {
        token[j] = int32_t(heard.tokens[size_t(j)]);
        second[j] = int32_t(heard.others[size_t(2 * j)]), third[j] = int32_t(heard.others[size_t(2 * j + 1)]);
        one[j] = heard.seen[size_t(j)];
        two[j] = heard.likely[size_t(2 * j)], three[j] = heard.likely[size_t(2 * j + 1)];
    }
    (void)ds41::p23b::apply_wpr_v2_multi_depth(m.miss, r.next_pos, k, 7, r.temperature, m.top_p, m.top_k, token, second,
                                               third, one, two, three, true, true, true);
    m.miss.clear();
    // `DS41_OCO_GUMBEL_CAL` is off, so this only makes 0 of what is no chance.
    ds41::p25b::OcoGumbelConfig off;
    off.enabled = off.logit_temp_enabled = false;
    ds41::p25b::OcoGumbelCalibrator calibrator;
    calibrator.reset(off);
    calibrator.calibrate_tree_probs(k, one, two, three, one, two, three);
    ds41::routing::DualConfCutoffConfig cutoff{};
    cutoff.enabled = true;
    cutoff.canonicalize();
    if (!cutoff.temp_eligible(r.temperature) || k < 2) return k;
    double all = 1;
    for (int j = 0; j < k; ++j) {
        all *= std::clamp(double(heard.sure[size_t(j)]), 0.0, 1.0);
        near |= std::fabs(all / 0.2 - 1) < 1e-6 || std::fabs(one[j] / 0.75 - 1) < 1e-6;
    }
    return ds41::routing::dual_conf_prefix_limit(k, heard.sure.data(), one, cutoff);
}

void put_bits(Words& in, const std::vector<float>& list) {
    in.push_back(uint32_t(list.size()));
    for (const float one : list) in.push_back(bits(one));
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t plays = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    std::vector<Want> wants;
    size_t requests = 0, passes = 0, lonely = 0, two = 0, cuts = 0, tails = 0, copies = 0, drafts = 0, changed = 0;
    size_t twice = 0;
    uint32_t ids = 0;
    for (size_t play = 0; play < plays; ++play) {
        const int most = below(3) == 0 ? 1 : below(2) ? 2 : below(2) ? 12 : 64;
        const int places[] = {600, 4096, 32768, 1 << 20};
        const int rows[] = {64, 100, 192, 512, 4096}, heads[] = {0, 48, 64, 192, 1024};
        const Limits limits{places[below(4)], rows[below(3) ? 4 : below(5)], heads[below(3) ? 4 : below(5)]};
        in.insert(in.end(), {0, uint32_t(limits.places), uint32_t(limits.rows), uint32_t(limits.heads)});
        std::vector<Request> all(64);
        std::vector<More> more(64);
        uint64_t steps = 0;
        const auto begin = [&](size_t slot) {
            Request r;
            More m;
            r.temperature = below(2) ? 0.0f : below(3) ? 0.6f : 1.0f;
            const int kinds[] = {2, 5, 50, 5000};
            r.kinds = kinds[below(4)], r.again = below(100), r.right = 30 + below(71);
            // A slot writes from the token after its prompt on, so there are at least two.
            // Passes take longer with a long text, and only then a pass with eight drafts is ever worth it.
            const int far = below(30) == 0 && limits.places > 200000 ? 30000 + below(100000) : 0;
            if (far && below(4)) r.kinds = 5000, r.again = 0, r.right = 100, r.temperature = below(3) ? 0.0f : 0.6f;
            for (int left = far + 2 + (below(5) ? below(400) : below(4)); left; --left) r.text.push_back(next_token(r));
            m.modest = below(5) == 0, longs += far > 0;
            r.next_pos = int(r.text.size()) - 1;
            r.left = below(4) ? 1 + below(400) : 1 + below(10);
            r.index->append_batch(reinterpret_cast<const int32_t*>(r.text.data()), r.text.size());
            m.id = ++ids, m.there = true;
            if (below(4) == 0) (below(2) ? m.top_p = 0.9f : float(m.top_k = 40));
            m.c1.reset(5), m.earned.reset(costs);
            in.insert(in.end(), {1, uint32_t(slot)});
            put(in, r.text);
            all[slot] = std::move(r), more[slot] = std::move(m);
            ++requests;
        };
        const auto put_writers = [&](const std::vector<int>& who) {
            in.push_back(uint32_t(who.size()));
            for (const int slot : who) {
                const Request& r = all[size_t(slot)];
                const More& m = more[size_t(slot)];
                in.insert(in.end(), {uint32_t(slot), m.id, bits(r.temperature), bits(m.top_p), uint32_t(m.top_k),
                                     uint32_t(r.left), m.can});
            }
        };
        const auto forget = [&](size_t slot) { // the request goes on, and what was learnt about it doesn't
            Request& r = all[slot];
            More& m = more[slot];
            r.score = {}, r.copies = {}, r.last_accepted = 0;
            m.c1 = {}, m.c1.reset(5), m.miss.clear(), m.earned.reset(costs);
        };
        for (int left = 100 + below(300); left; --left) {
            int active = 0;
            for (const More& m : more) active += m.there;
            while (active < most && (active == 0 || below(most > 2 ? 3 : 25) == 0)) {
                size_t slot = size_t(below(64));
                while (more[slot].there) slot = (slot + 1) % 64;
                begin(slot), ++active;
            }
            std::vector<int> who, idle;
            for (int slot = 0; slot < 64; ++slot) {
                if (!more[size_t(slot)].there) continue;
                if (below(200) == 0) { idle.push_back(slot); continue; } // not in this pass
                more[size_t(slot)].can = below(60) != 0;
                who.push_back(slot);
            }
            if (below(3) == 0) std::shuffle(who.begin(), who.end(), rng);
            if (int(who.size()) > std::min(64, limits.rows) || who.empty()) continue;
            // `plan` hears that these don't write. If nobody does, the loop doesn't call it, and nothing is forgotten.
            for (const int slot : idle) forget(size_t(slot));
            const int held = active + (below(4) ? 0 : below(3));
            const bool alone = held == 1 && who.size() == 1, empty = below(3) != 0;
            // Now and then nothing runs after the plan, and the next one is about the same texts.
            const bool again = below(40) == 0;
            std::vector<Request> all_before;
            std::vector<More> more_before;
            if (again) all_before = all, more_before = more;
            ++steps, ++passes, lonely += alone, two += held == 2 && who.size() == 2;
            Want want{play, false, {}, {}};
            in.insert(in.end(), {3, uint32_t(held), empty});
            put_writers(who);
            std::vector<int> may;
            for (const int slot : who) {
                may.push_back(all[size_t(slot)].left);
                if (!more[size_t(slot)].can) all[size_t(slot)].left = 0;
            }
            near = false;
            for (const int slot : who) more[size_t(slot)].depth = more[size_t(slot)].before = -1;
            std::vector<Slot> slots = alone
                ? plan_alone(all[size_t(who[0])], more[size_t(who[0])], limits) : plan(all, who, limits, steps);
            for (size_t i = 0; i < who.size(); ++i) all[size_t(who[i])].left = may[i];
            const int deepest = deepest_of(slots);
            int neural = 0;
            Words asked;
            for (size_t i = 0; i < who.size(); ++i) {
                const Request& r = all[size_t(who[i])];
                if (slots[i].neural < 0) continue;
                ++neural;
                asked.insert(asked.end(), {uint32_t(who[i]), r.text.back(), uint32_t(r.next_pos), uint32_t(slots[i].k),
                                           bits(r.temperature)});
            }
            want.order = {uint32_t(deepest), uint32_t(neural)};
            want.order.insert(want.order.end(), asked.begin(), asked.end());
            // How each text goes on in truth, and what the drafter makes of it.
            Heard heard;
            std::vector<Words> truth;
            std::vector<int> there; // the drafts of each slot before a missing one
            for (size_t i = 0; i < who.size(); ++i) {
                Request& r = all[size_t(who[i])];
                const size_t length = r.text.size();
                for (int j = 0; j < 10; ++j) r.text.push_back(next_token(r));
                truth.emplace_back(r.text.begin() + long(length), r.text.end());
                r.text.resize(length), r.copying = 0;
                there.push_back(8);
                if (slots[i].neural < 0) continue;
                const bool none = below(100) == 0;
                for (int j = 0; j < deepest; ++j) {
                    const bool hole = below(400) == 0;
                    if (hole) there[i] = std::min(there[i], j);
                    heard.tokens.push_back(hole ? kNone : below(100) < r.right ? truth[i][size_t(j)]
                                                                               : uint32_t(below(r.kinds)));
                    const bool modest = more[size_t(who[i])].modest;
                    const float p = below(100) < r.right ? 1 - some() * some() * 0.3f : some();
                    const float sure = modest ? 0.7f + 0.2f * p : p;
                    heard.sure.push_back(none ? below(2) ? -1.0f : NAN : below(200) ? sure : some() * 1e-5f);
                    const float close = modest ? 1 - some() * some() * 1e-3f
                                               : std::min(1.0f, std::max(0.0f, p + (some() - 0.5f) * 0.3f));
                    heard.seen.push_back(below(50) ? close : below(2) ? some() : NAN);
                }
            }
            for (int j = 0; j < 2 * deepest && neural == 1; ++j) {
                const auto& next = truth[size_t(std::find_if(slots.begin(), slots.end(), [](const Slot& slot) {
                    return slot.neural >= 0;
                }) - slots.begin())];
                heard.others.push_back(below(8) == 0 ? kNone : below(3) ? uint32_t(below(5)) : next[size_t(j / 2)]);
                heard.likely.push_back(some() * 0.4f);
            }
            const bool bad = neural > 0 && below(300) == 0;
            Heard told = heard;
            if (bad) below(2) ? told.sure.push_back(0) : told.seen.pop_back();
            put(in, told.tokens), put_bits(in, told.sure), put_bits(in, told.seen);
            in.push_back(uint32_t(told.others.size()));
            for (size_t j = 0; j < told.others.size(); ++j) in.insert(in.end(), {told.others[j], bits(told.likely[j])});
            want.order.push_back(!bad);
            // How many are checked, and what follows them.
            std::vector<Words> checked(who.size());
            std::vector<int> after(who.size(), 0);
            if (bad) {
                for (Slot& slot : slots) slot = Slot{};
            } else {
                const bool was = near;
                Pass pass = cut(all, who, slots, heard.seen, heard.sure, limits, steps);
                near = was || pass.finer != pass.counts;
                rounded += near && !was;
                bool whole = held <= 2;
                if (who.size() == 1 && slots[0].neural >= 0) {
                    const int known = std::min(slots[0].k, there[0]);
                    // `can_try_spec_fork`
                    const bool may = empty && slots[0].k + 2 <= std::min(192, limits.rows);
                    pass.counts[0] = stay(all[size_t(who[0])], more[size_t(who[0])], known, heard, alone, may);
                    cuts += pass.counts[0] < known;
                    // `b2_k_limit`: no text follows a tree with a branch.
                    whole &= pass.counts[0] == slots[0].k && more[size_t(who[0])].before < 0;
                }
                // 4212 to 4545
                int batch = std::min(192, limits.rows), used = 0;
                if (who.size() >= 2) batch = std::min(batch, ds41::conc_unify::resolve_conc_b18_row_cap(
                    int(who.size()), true, Budget::row_budget(int(who.size()), Budget::kPolicyScored)));
                for (const int count : pass.counts) used += count + 1;
                for (size_t i = 0; i < who.size(); ++i) {
                    const Request& r = all[size_t(who[i])];
                    Slot& slot = slots[i];
                    slot.k = pass.counts[i];
                    if (slot.neural < 0) {
                        for (int j = 0; j < slot.k; ++j) checked[i].push_back(uint32_t(slot.is.tokens[j]));
                        copies += slot.k > 0;
                        continue;
                    }
                    const auto from = heard.tokens.begin() + slot.neural * deepest;
                    checked[i].assign(from, from + std::min(slot.k, there[i]));
                    const int pos = std::max(0, limits.places - 1 - r.next_pos), gen = std::max(0, r.left - 1);
                    // 3764: a sampled tree has its own bound, and here the tree has all drafts that stayed.
                    int bound = 8;
                    if (who.size() == 1 && r.temperature > 0)
                        bound = ds41::routing::sam_chain_k_limit(slot.k, slot.drafted, std::min(8, limits.rows), 0,
                                                                 ds41::routing::routing_sam_chain_enabled());
                    const int room = std::min({4, std::min({bound, pos, gen}) - slot.k, batch - used});
                    if (!whole || slot.k < 1 || there[i] < slot.k || room < 2) continue;
                    std::vector<int32_t> tail(r.text.end() - long(std::min<size_t>(65, r.text.size())), r.text.end());
                    tail.insert(tail.end(), checked[i].begin(), checked[i].end());
                    const auto found = r.index->propose_for_tail(tail.data(), tail.size(), room);
                    if (found.count < 2) continue;
                    after[i] = found.count, used += found.count, ++tails;
                    more[size_t(who[i])].depth = -1; // 6111: `sam_chain_tokens` isn't empty
                    for (int j = 0; j < found.count; ++j) checked[i].push_back(uint32_t(found.tokens[j]));
                }
            }
            want.near = near;
            wants.push_back(want);
            const auto fewer = [&](size_t i, int most) {
                if (int(checked[i].size()) <= most) return;
                checked[i].resize(size_t(most));
                slots[i].k = std::min(slots[i].k, most), after[i] = most - slots[i].k;
            };
            // Now and then a request goes, or another one begins, before the pass runs. One that begins in a free slot
            // runs without drafts.
            std::vector<int> now = who;
            int late = -1;
            if (!again && below(40) == 0 && who.size() < size_t(std::min(64, limits.rows))) {
                late = below(64);
                while (more[size_t(late)].there) late = (late + 1) % 64;
                begin(size_t(late)), now.push_back(late), ++changed;
            }
            if (!again && below(40) == 0) {
                ++changed;
                const size_t at = size_t(below(int(who.size())));
                if (below(2)) now.erase(now.begin() + long(at)), more[size_t(who[at])].there = false;
                else begin(size_t(who[at]));
                checked[at].clear(), slots[at] = Slot{}, after[at] = -1;
            }
            // A request more has a row more, and then the last slots may have fewer drafts.
            int spare = std::min(192, limits.rows) - int(now.size());
            for (int slot = 0; slot < 64; ++slot) {
                const size_t i = size_t(std::find(who.begin(), who.end(), slot) - who.begin());
                if (i < who.size() && after[i] >= 0) fewer(i, spare), spare -= int(checked[i].size());
            }
            in.push_back(4);
            put_writers(now);
            Want ready{play, near, {}, std::vector<Words>(64)};
            for (size_t i = 0; i < who.size(); ++i)
                ready.drafts[size_t(who[i])] = checked[i], drafts += checked[i].size();
            for (const int slot : now) {
                const size_t i = size_t(std::find(who.begin(), who.end(), slot) - who.begin());
                const bool tries = i < who.size() && after[i] >= 0 && more[size_t(slot)].before >= 0;
                ready.tries.push_back(tries ? uint32_t(more[size_t(slot)].before) : kNone);
                ready.tries.push_back(tries ? more[size_t(slot)].other : kNone);
            }
            wants.push_back(ready);
            if (again) {
                all = std::move(all_before), more = std::move(more_before), ++twice;
                continue;
            }
            if (late >= 0) {
                Request& r = all[size_t(late)];
                const uint32_t token = next_token(r);
                in.insert(in.end(), {5, uint32_t(late), more[size_t(late)].id, 0, 0, 0, 1, token, 1, token});
                in.insert(in.end(), {2, uint32_t(late), 1, token});
                r.text.push_back(token), r.index->append(int32_t(token)), ++r.next_pos;
                more[size_t(late)].there = --r.left > 0;
            }
            for (size_t i = 0; i < who.size(); ++i) {
                Request& r = all[size_t(who[i])];
                More& m = more[size_t(who[i])];
                if (after[i] < 0) continue; // what began meanwhile runs in the next pass
                Slot& slot = slots[i];
                if (below(50) == 0 && !checked[i].empty()) // there were no pages for all of them
                    fewer(i, below(int(checked[i].size())));
                slot.k = std::min(slot.k, int(checked[i].size()) - after[i]);
                const int count = int(checked[i].size()), base_pos = r.next_pos;
                int accepted = 0;
                while (accepted < count && checked[i][size_t(accepted)] == truth[i][size_t(accepted)]) ++accepted;
                Words chosen, tokens;
                for (int j = 0; j <= count; ++j)
                    chosen.push_back(j <= accepted || below(2) ? truth[i][size_t(j)] : uint32_t(below(r.kinds)));
                const bool fails = below(300) == 0;
                // 4761 and 5338: the branch runs if its draft is checked, its token isn't the last one, and it has pages.
                const bool tried = m.before >= 0 && m.before < count && m.before + 1 < r.left && below(10) != 0;
                const bool hit = tried && accepted == m.before && truth[i][size_t(accepted)] == m.other;
                if (!fails) tokens.assign(truth[i].begin(), truth[i].begin() + std::min(accepted + 1 + hit, r.left));
                if (fails) chosen.assign(chosen.size(), kNone);
                const int emitted = int(tokens.size()), own = std::min(accepted, slot.k);
                const int stays = std::max(0, emitted - accepted - 1); // `win_fork_kv_len`
                won += stays > 0;
                in.insert(in.end(), {5, uint32_t(who[i]), m.id, uint32_t(count), tried, uint32_t(stays)});
                put(in, chosen), put(in, tokens);
                in.insert(in.end(), {2, uint32_t(who[i])});
                put(in, tokens);
                for (const uint32_t token : tokens) r.text.push_back(token), r.index->append(int32_t(token));
                // 5650 to 5845
                m.miss.clear();
                if (count > 0 && accepted < count && emitted > 0 && stays == 0)
                    m.miss.record_multi(reinterpret_cast<const int32_t*>(chosen.data()) + accepted + 1, nullptr,
                                        std::min(4, count - accepted), base_pos + accepted + 1, 7, r.temperature,
                                        m.top_p, m.top_k);
                r.last_accepted = count > 0 && emitted > 0 ? own + stays : 0;
                if (slot.neural >= 0 && slot.survivals > 0 && emitted > 0)
                    r.score.observe(slot.survival, slot.survivals, slot.k, own);
                if (emitted > 0 && slot.copy && slot.k > 0) {
                    r.copies.observe_wide(slot.k, own);
                    if (alone && !bad) m.c1.observe_pld_step(slot.k, own);
                } else if (emitted > 0) {
                    // `fork_step_ms`
                    const double ms = tried ? times.renewal_cost_us(base_pos, times.fork_row_ms).step_us(count, 1) / 1e3
                                            : times.step_ms(count + 1, 0, base_pos);
                    if (slot.k > 0) r.copies.observe_narrow(emitted, ms);
                    if (alone && !bad)
                        m.c1.observe_neural_step(
                            slot.k, own, emitted, m.c1.modeled_primary_ms(prices, slot.k, 0.001 * extra_us(r)), 5,
                            config);
                }
                // 6094 to 6151
                if (m.depth >= 0 && count == m.depth && after[i] == 0 && tried == (m.before >= 0))
                    m.earned.observe_step(costs, emitted, m.emit, m.ms, false), ++kept;
                r.next_pos += emitted, r.left -= emitted;
                if (r.left <= 0 || r.next_pos >= limits.places - 1 || below(400) == 0) m.there = false;
            }
        }
    }
    const std::string name = "/tmp/guesses_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(1);
    size_t have = 0, at = 0;
    while (const size_t some = std::fread(got.data() + have, 4, got.size() - have, program))
        if ((have += some) == got.size()) got.resize(2 * have);
    got.resize(have);
    const int status = pclose(program);
    std::remove(name.c_str());

    size_t wrong = status != 0, others = 0, skipped = 0, lost = size_t(-1);
    const auto word = [&]() { return at < got.size() ? got[at++] : (++at, 0u); };
    for (size_t i = 0; i < wants.size() && at <= got.size(); ++i) {
        const Want& want = wants[i];
        bool same = true;
        std::string how; // the first difference: what the C++ says, and what the port does
        if (!want.order.empty()) {
            Words order{word(), word()};
            for (size_t j = 0, all = std::min<size_t>(5 * order[1], 400) + 1; j < all; ++j) order.push_back(word());
            same = order == want.order;
            if (!same) how = "an order of" + show(want.order) + " and not of" + show(order);
        } else {
            for (size_t slot = 0; slot < want.drafts.size(); ++slot) {
                Words list(std::min(word(), 9u));
                for (uint32_t& token : list) token = word();
                if (same && list != want.drafts[slot])
                    how = "slot " + std::to_string(slot) + " has the drafts" + show(want.drafts[slot]) + " and not"
                        + show(list);
                same &= list == want.drafts[slot];
            }
            Words tries;
            for (size_t j = 0; j < want.tries.size(); ++j) tries.push_back(word());
            if (same && tries != want.tries) how = "branches of" + show(want.tries) + " and not of" + show(tries);
            same &= tries == want.tries;
        }
        if (want.play == lost) { ++skipped; continue; }
        if (same) continue;
        lost = want.play;
        (want.near ? others : wrong)++;
        if (!want.near && wrong < 6)
            std::printf("play %zu, answer %zu: %s\n", want.play, i, how.c_str());
    }
    wrong += at != got.size();
    std::printf("%zu requests, %zu with a long text, %zu passes, %zu with one request and %zu with two; %zu copies, "
                "%zu drafts, %zu cuts, %zu tails, %zu changes before a pass, %zu plans twice; %zu greedy trees, %zu "
                "with fewer drafts, %zu with eight, %zu of these in place of a tree, %zu with a branch, %zu branches that won, %zu went as "
                "planned; %zu shares "
                "that doubles would change, %zu plays with another choice, %zu answers after it; exit %d: %zu wrong\n",
                requests, longs, passes, lonely, two, copies, drafts, cuts, tails, changed, twice, planned, shorter,
                eights, instead, branches, won, kept, rounded, others, skipped, status, wrong);
    return wrong != 0;
}
