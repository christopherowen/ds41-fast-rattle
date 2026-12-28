// Compares `guesses` with the C++ that it replaces, by way of the program `guesses_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/guesses_diff.cpp -o guesses_diff
//   ./guesses_diff PLAYS SEED tests/guesses_run/guesses_run
// The program `edits_run` is the tokenizer of the C++, and has to be in tests/edits_run beside the folder of the other.
//
// A play is some hundreds of passes with up to 64 requests that come and go, and often with one or two. The functions
// are the C++ itself, called in the order of `step_locked_tp4`; `drafts_play.hpp` has what it does with several slots.
// Compared are the drafter's orders, and the drafts and the branch of each pass. What has no counterpart in the C++ is by
// its definition: a slot that can't draft, a token that is missing, an answer of the wrong size or none, and a request
// that goes or comes between the drafter's answer and the pass. As in `drafts_diff.cpp`, a play ends for the comparison
// at a tie.
#include "drafts_play.hpp"
#include "edits_play.hpp"

#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "tree_judge.hpp"

#include <functional>

namespace {
constexpr uint32_t kNone = 0xffffffffu;
const ds41::c1::C1AdaptConfig config{};
const ds41::c1::TreeCostV2Config prices{};
const ds41::c1::TreeCostV2Config costs = ds41::c1::TreeCostV2Config::from_env();
const ds41::StaticSpecCostTable times{};
size_t planned = 0, shorter = 0, eights = 0, instead = 0, kept = 0, longs = 0, rounded = 0;
size_t tables = 0, tabled = 0, behind = 0, fronts = 0, fronted = 0, tails_edited = 0, longest = 0;
size_t trees = 0, branches = 0, questions = 0, longer = 0, sides = 0, taken = 0;

// What the C++ knows of a text for copies with changes, and how much of the text that is.
struct Edits { ds41::edit_copy::EditCopy copy; size_t given; };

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
    std::shared_ptr<ds41::routing::History> routes = std::make_shared<ds41::routing::History>();
    // What the tree of this pass has, or -1 if none was planned.
    int depth = -1;
    double emit = 1, ms = 0;
    bool sampled = false;
    // The branch: so many drafts before it, or -1, and its tokens.
    int before = -1;
    Words side;
    // So many tokens are the prompt. The answer may be known already, and repeats parts of the prompt with changes.
    size_t prompt = 0, said = 0;
    Words script;
    std::shared_ptr<Edits> edits;
};

// The port reads only the text of the request that was alone last, and not all of a long one at once: 16384 tokens of
// the prompt in a pass, or a 32nd as many of the answer.
struct Lone {
    uint32_t id = 0;
    size_t read = 0;
    bool whole = false;
} lone;

void read_on(const Request& r, const More& m) {
    if (lone.id != m.id) lone = {m.id, 0, false};
    for (size_t left = 16384; lone.read < r.text.size() && left; ++lone.read)
        left -= std::min<size_t>(left, lone.read < m.prompt ? 1 : 32);
    lone.whole = lone.read == r.text.size();
}

const ds41::edit_copy::EditCopy& copy_of(const Request& r, More& m) {
    const auto text = reinterpret_cast<const int32_t*>(r.text.data());
    if (!m.edits) {
        const ds41::edit_copy::Tokenizer words{nullptr, edits_play::text_of, edits_play::encode};
        m.edits = std::make_shared<Edits>(Edits{ds41::edit_copy::EditCopy(words), m.prompt});
        m.edits->copy.store_prompt(text, m.prompt);
    }
    for (; m.edits->given < r.text.size(); ++m.edits->given) m.edits->copy.store(text[m.edits->given]);
    m.edits->copy.catch_up();
    return m.edits->copy;
}

// What the drafter would say about the tokens after a second one.
struct Later {
    int before = 0, wanted = 0;
    uint32_t token = 0;
    // What it says, if it answers.
    bool answers = false;
    Words tokens;
    std::vector<float> seen;
};

struct Want {
    size_t play;
    bool near;
    Words order; // empty for `ready`
    std::vector<Words> drafts;
    Words side; // as the port says it, for `ready`
    Later later;
    bool heard = false, fits = false; // whether there is an answer to `later`, and whether it has the right size
};

std::string show(const Words& list) {
    std::string all = " [";
    for (const uint32_t one : list) all += (all.size() > 2 ? " " : "") + std::to_string(one);
    return all + "]";
}

int extra_us(const Request& r) { return int(times.floor_us(r.next_pos) - times.floor_us(0)); }

// 292, 2092 and 5684: the tables learn the text. The C++ gives them the whole prompt at once. The port gives them 8192
// tokens before each pass, and doesn't ask them before they know all of it.
void study(Request& r) {
    if (r.temperature > 0) return;
    if (!r.tables) r.tables = std::make_shared<ds41::tage_ras::TageRasPredictor>(ds41::tage_ras::TageRasConfig{});
    const size_t count = std::min<size_t>(r.text.size() - r.learnt, 8192);
    r.tables->on_tokens_committed(0, reinterpret_cast<const int32_t*>(r.text.data()) + r.learnt, count);
    r.learnt += count, behind += r.learnt < r.text.size();
}

// 3245 and 5350: how much of a copy with changes is taken. `near` hears if two lengths are as good as each other.
template <typename Time>
int length_of(const ds41::edit_copy::Draft& is, double rate, double chain, double tokens, double before, Time time) {
    double reach = chain, brings = tokens, best = 0, second = -INFINITY;
    for (int n = 1; n <= is.n; ++n) {
        brings += reach *= double(is.p[n - 1]);
        const double gain = brings - rate * (time(n) - before);
        if (gain > best) second = best, best = gain; else second = std::max(second, gain);
    }
    near |= best - second < 1e-4;
    return ds41::edit_copy::best_length(is, rate, chain, tokens, before, time);
}

// 2126 to 2175, 2413 to 2510 and 3238 to 3256: the source of the only request's drafts.
std::vector<Slot> plan_alone(Request& r, More& m, const Limits& limits) {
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
    const bool plain = ds41::c1::is_pld_sampler_eligible(true, ds41::bverify::SpecVerifyPolicy::Gumbel, true,
                                                         r.temperature, m.top_p, m.top_k);
    if (k > 0 && plain && lone.whole) {
        const auto is = copy_of(r, m).propose(std::min({ds41::kv_layout::kMaxCopyK, pos, gen, room}));
        const double other = ms - ds41::edit_copy::drafter_ms(4, k);
        const int length = length_of(is, m.c1.neural_rate(k, prices, ms), 1.0, 1.0 - ds41::edit_copy::kFrontMargin, 0.0,
                                     [&](int n) { return prices.primary_ms(n) + other; });
        if (length > 0) {
            slot.told.assign(is.token, is.token + length);
            slot.k = slot.drafted = length, ++fronts, fronted += size_t(length);
            return {slot};
        }
    }
    if (k > 0 && plain) {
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
    if (!slot.copy) slot.told = certain(r, k);
    if (!slot.told.empty()) slot.k = int(slot.told.size());
    if (slot.k > 0 && !slot.copy && slot.told.empty()) slot.neural = 0;
    slot.drafted = slot.k;
    return {slot};
}

struct Heard {
    Words tokens, others, after;
    std::vector<float> sure, seen, likely, follows;
};

bool tie(double a, double b) { return std::fabs(a - b) <= 2e-6 * std::max(1.0, std::fabs(a)); }

// 3867 to 3994: how many drafts of a slot stay whose tokens are the likeliest ones, and its branch.
int grow(const Request& r, More& m, int k, const Heard& heard, bool alone, bool free) {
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
    const int forks = free && k >= 2; // 2874
    OptTreePlan plan =
        plan_opt_tree(k, sure, one, two, other, forks, 192, tps, costs, ms, nullptr, kOptTreeWeights, line);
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
        const int at = plan.num_forks ? plan.fork_depth[0] : -1;
        double gain[8]{};
        reach = emit = 1;
        for (int j = 0; j <= std::min(k, 7); ++j) {
            if (j > 0) gain[j - 1] = reach * plan.s[j - 1], emit += reach *= plan.q[j - 1];
            const double alike = emit - micro * (costs.primary_ms(j) + ms);
            near |= (j != plan.k || at >= 0) && tie(alike, value);
            for (int i = 0; forks && i < j && j < 7; ++i)
                near |= (j != plan.k || i != at) && gain[i] > 0
                    && tie(alike + gain[i] - micro * costs.sibling_ms, value);
        }
        double more = 0, longer = 1;
        const bool eight = alone && k == 8 && should_choose_linear_k8(plan.q, k, plan.expected_emit, plan.expected_ms,
                                                                      costs, ms, nullptr, tested, &more, &longer);
        near |= alone && k == 8
            && tie(more / longer / (plan.expected_emit / plan.expected_ms) / (tested ? 1 : 1.05), 1);
        if (eight) plan.k = 8, plan.num_forks = 0, plan.expected_emit = more, plan.expected_ms = longer, ++instead;
        m.depth = plan.k, m.emit = plan.expected_emit, m.ms = plan.expected_ms;
        if (plan.num_forks) m.before = plan.fork_depth[0], m.side = {heard.others[size_t(2 * m.before)]}, ++branches;
    } else {
        m.depth = std::min(k, line), m.emit = 1, m.ms = double(costs.step_us(m.depth, 0, 0, extra_us(r))) * 0.001;
    }
    ++planned, shorter += m.depth < k, eights += m.depth == 8;
    return m.depth;
}

// 3606 to 3860: the same for a slot whose tokens are drawn. The last miss has changed the guesses already, and `kept`
// of them count.
int reach_out(const Request& r, More& m, int k, int kept, const int32_t* token, const int32_t* second,
              const int32_t* third, const double* one, double* two, double* three, bool alone, bool free,
              const Heard& heard, const std::function<void(Later&)>& ask, Later& later) {
    using namespace ds41::routing;
    static const ds41::ytree_p28a::YTreeForkContConfig cfg{};
    for (int j = 0; j < k; ++j) {
        if (second[j] < 0 || second[j] == token[j]) two[j] = 0;
        if (third[j] < 0 || third[j] == token[j] || third[j] == second[j]) three[j] = 0;
    }
    const History& history = *m.routes;
    Planner plan{};
    plan.prepare(std::min(k, kept), one, two, three, {});
    plan.budget = {8, free, 1};
    plan.prices = times.renewal_cost_us(r.next_pos, cfg.effective_cont_row_ms(float(times.fork_row_ms)));
    plan.cost_v2 = costs, plan.kv_delta_us = extra_us(r);
    plan.hurdle = m.earned.effective_hurdle(costs, plan.hurdle);
    plan.chain[0] = history.find(int32_t(r.text.back()));
    for (int j = 0; j < plan.available; ++j) {
        plan.chain[j + 1] = history.find(token[j]);
        plan.alt[2 * j] = history.find(second[j]), plan.alt[2 * j + 1] = history.find(third[j]);
    }
    const Judge judge{plan, history, double(plan.hurdle.emit_q24) / 16777216 / double(plan.hurdle.cost_us)};
    // The question, and the answer or what the drafter said about it at first.
    int before = -1, count = 0, asked[2] = {-1, -1};
    float hits[2]{};
    bool ready = true;
    if (free && k >= 2 && plan.available >= 2) {
        const uint8_t pure[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        const int there = second[0] >= 0 && second[0] == int32_t(heard.others[0]) ? int(heard.after.size()) : 0;
        near |= judge.asks_tied(there, of(plan.plan()));
        const auto is = plan.preflight(k, pure, second, cfg, there);
        if (is.should_run && is.num_cont >= 1) {
            ready = is.fork_depth == 0 && there >= is.num_cont;
            Words tokens = heard.after;
            std::vector<float> seen = heard.follows;
            if (!ready) {
                near |= judge.tied(); // the port has a plan without the answer, and it may stay
                later.before = is.fork_depth, later.token = uint32_t(is.alt_tok), later.wanted = is.num_cont;
                ask(later), ++questions;
                tokens = later.tokens, seen = later.seen;
            }
            if (ready || later.answers) {
                before = is.fork_depth, count = is.num_cont;
                for (int c = 0; c < count; ++c) {
                    asked[c] = int(tokens[size_t(c)]);
                    hits[c] = std::isfinite(seen[size_t(c)]) ? std::clamp(seen[size_t(c)], 0.0f, 1.0f) : 0.0f;
                    plan.continuation[c] = history.find(asked[c]);
                }
            }
        }
    }
    near |= judge.tied(before, count, asked, hits);
    const auto best = plan.plan({before, count, {hits[0], hits[1]}, 80}, nullptr, ready);
    m.depth = best.K, m.emit = best.expected_emit, m.ms = best.expected_ms, m.sampled = true, ++trees;
    double chances[8]{}, more = 0, long_ms = 1;
    for (int j = 0; j < k; ++j) chances[j] = one[j];
    if (alone && k >= 8 && kept >= 8) {
        const bool eight = ds41::c1::should_choose_linear_k8(chances, k, m.emit, m.ms, costs, extra_us(r) * 0.001,
                                                             nullptr, m.c1.m9_tested, &more, &long_ms);
        near |= tie(more / long_ms / (m.emit / m.ms) / (m.c1.m9_tested ? 1 : 1.05), 1);
        if (eight) {
            m.depth = 8, m.emit = more, m.ms = long_ms, ++instead;
            return 8;
        }
    }
    if (best.F) {
        m.before = best.fork_depth[0], ++branches, longer += best.fork_len[0] > 1;
        m.side = {uint32_t(best.fork_rank[0] == 2 ? third[m.before] : second[m.before])};
        for (int c = 0; c + 1 < best.fork_len[0]; ++c) m.side.push_back(uint32_t(asked[c]));
    }
    return m.depth;
}

// 3423 to 3541: how many of one slot's drafts stay.
int stay(const Request& r, More& m, int k, const Heard& heard, bool alone, bool free,
         const std::function<void(Later&)>& ask, Later& later) {
    if (k < 1) return k;
    if (r.temperature <= 0) return grow(r, m, k, heard, alone, free);
    free &= m.top_p >= 1 && m.top_k <= 0; // 2888
    int32_t token[8], second[8], third[8];
    double one[8], two[8], three[8];
    for (int j = 0; j < k; ++j) {
        token[j] = int32_t(heard.tokens[size_t(j)]);
        second[j] = int32_t(heard.others[size_t(2 * j)]), third[j] = int32_t(heard.others[size_t(2 * j + 1)]);
        one[j] = heard.seen[size_t(j)];
        two[j] = heard.likely[size_t(2 * j)], three[j] = heard.likely[size_t(2 * j + 1)];
    }
    // Where one of these is no number, the port takes 0 for it. The C++ makes 0 of the one after it too, if the last miss
    // changes that place.
    for (int j = 0; j < m.miss.num_entries; ++j) {
        const int place = m.miss.entries[j].abs_pos - r.next_pos;
        near |= place >= 0 && place < k && !(std::isfinite(one[place]) && std::isfinite(two[place]) && std::isfinite(three[place]));
    }
    (void)ds41::p23b::apply_wpr_v2_multi_depth(m.miss, r.next_pos, k, 7, r.temperature, m.top_p, m.top_k, token, second,
                                               free ? third : nullptr, one, two, free ? three : nullptr, true, free,
                                               true);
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
    int kept = k;
    if (cutoff.temp_eligible(r.temperature) && k >= 2) {
        double all = 1;
        for (int j = 0; j < k; ++j) {
            all *= std::clamp(double(heard.sure[size_t(j)]), 0.0, 1.0);
            near |= std::fabs(all / 0.2 - 1) < 1e-6 || std::fabs(one[j] / 0.75 - 1) < 1e-6;
        }
        kept = ds41::routing::dual_conf_prefix_limit(k, heard.sure.data(), one, cutoff);
    }
    return reach_out(r, m, k, kept, token, second, third, one, two, three, alone, free, heard, ask, later);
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
    std::string tokenizer = argv[3];
    for (size_t at = 0; (at = tokenizer.find("guesses_run", at)) != std::string::npos;)
        tokenizer.replace(at, 11, "edits_run");
    edits_play::start(tokenizer.c_str());
    Words in;
    std::vector<Want> wants;
    size_t requests = 0, passes = 0, lonely = 0, two = 0, cuts = 0, tails = 0, copies = 0, drafts = 0, changed = 0;
    size_t twice = 0, scripts = 0;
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
            r.left = below(4) ? 1 + below(400) : 1 + below(10);
            m.prompt = r.text.size() - 1 - size_t(below(4) ? 0 : below(int(std::min<size_t>(r.text.size(), 5))));
            if (!far && below(most == 1 ? 2 : 6) == 0) {
                edits_play::rng.seed(rng());
                const edits_play::Request is = edits_play::request();
                const size_t first = is.prompt.empty() ? 2 : 1 + size_t(below(3));
                if (is.answer.size() > 20 && is.prompt.size() + 100 < size_t(limits.places)) {
                    r.text.assign(is.prompt.begin(), is.prompt.end());
                    r.text.insert(r.text.end(), is.answer.begin(), is.answer.begin() + long(first));
                    m.prompt = is.prompt.size(), m.script.assign(is.answer.begin(), is.answer.end()), m.said = first;
                    r.left = 50 + below(400), ++scripts;
                }
            }
            r.next_pos = int(r.text.size()) - 1;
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
                                     uint32_t(r.left), m.can, uint32_t(m.prompt)});
            }
        };
        const auto forget = [&](size_t slot) { // the request goes on, and what was learnt about it doesn't
            Request& r = all[slot];
            More& m = more[slot];
            r.score = {}, r.copies = {}, r.last_accepted = 0;
            r.tables = nullptr, r.learnt = 0;
            m.c1 = {}, m.c1.reset(5), m.miss.clear(), m.earned.reset(costs);
            m.routes = std::make_shared<ds41::routing::History>();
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
            const bool alone = held == 1 && who.size() == 1;
            // Now and then nothing runs after the plan, and the next one is about the same texts.
            const bool again = below(40) == 0;
            std::vector<Request> all_before;
            std::vector<More> more_before;
            if (again) all_before = all, more_before = more;
            ++steps, ++passes, lonely += alone, two += held == 2 && who.size() == 2;
            const bool free = below(4) != 0; // there is a slot for a branch
            Want want;
            want.play = play;
            in.insert(in.end(), {3, uint32_t(held), free});
            put_writers(who);
            std::vector<int> may;
            for (const int slot : who) {
                may.push_back(all[size_t(slot)].left);
                if (!more[size_t(slot)].can) all[size_t(slot)].left = 0;
            }
            near = false;
            for (const int slot : who) {
                More& m = more[size_t(slot)];
                if (m.can) study(all[size_t(slot)]);
                m.depth = m.before = -1, m.sampled = false, m.side.clear();
            }
            if (alone && more[size_t(who[0])].can) read_on(all[size_t(who[0])], more[size_t(who[0])]);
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
                const More& m = more[size_t(who[i])];
                const size_t length = r.text.size();
                for (size_t j = m.said; j < m.said + 17; ++j)
                    r.text.push_back(j < m.script.size() ? m.script[j] : next_token(r));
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
            const Words* real = nullptr; // how the text of the only slot with drafts goes on
            for (size_t i = 0; i < who.size() && neural == 1; ++i) if (slots[i].neural >= 0) real = &truth[i];
            for (int j = 0; j < 2 * deepest && neural == 1; ++j) {
                heard.others.push_back(below(8) == 0 ? kNone : below(2) ? (*real)[size_t(j / 2)] : uint32_t(below(5)));
                heard.likely.push_back(below(100) ? some() * 0.4f : below(2) ? some() : NAN);
            }
            // The tokens of a branch behind `before` drafts.
            const auto say = [&](int before, int count, Words& tokens, std::vector<float>& seen) {
                for (int c = 0; c < count; ++c) {
                    const size_t at = size_t(std::min(before + 1 + c, 9));
                    tokens.push_back(below(4) ? (*real)[at] : uint32_t(below(5)));
                    seen.push_back(below(30) ? some() : below(2) ? 1.0f : NAN);
                }
            };
            if (neural == 1 && below(4)) say(0, below(3), heard.after, heard.follows);
            const bool bad = neural > 0 && below(300) == 0;
            Heard told = heard;
            if (bad) below(2) ? told.sure.push_back(0) : told.seen.pop_back();
            // Now and then one of them is missing.
            const bool gap = !heard.after.empty() && below(20) == 0;
            if (gap) {
                const size_t at = size_t(below(int(heard.after.size())));
                told.after[at] = kNone, heard.after.resize(at), heard.follows.resize(at);
            }
            put(in, told.tokens), put_bits(in, told.sure), put_bits(in, told.seen);
            const auto put_likely = [&](const Words& tokens, const std::vector<float>& chances) {
                in.push_back(uint32_t(tokens.size()));
                for (size_t j = 0; j < tokens.size(); ++j) in.insert(in.end(), {tokens[j], bits(chances[j])});
            };
            put_likely(told.others, told.likely), put_likely(told.after, told.follows);
            want.order.push_back(!bad);
            Words answer{0}; // what `followed` hears
            const auto ask = [&](Later& later) {
                say(later.before, later.wanted, later.tokens, later.seen);
                Words tokens = later.tokens;
                std::vector<float> seen = later.seen;
                const int how = below(40);
                later.answers = how > 3, want.fits = how == 0 || how > 3;
                if (how == 0) tokens[size_t(below(later.wanted))] = kNone;
                if (how == 1) tokens.pop_back();
                if (how == 2) seen.push_back(0);
                if (how == 3) return; // nobody answers
                answer = {1};
                put(answer, tokens), put_bits(answer, seen);
            };
            // How many are checked, and what follows them.
            std::vector<Words> checked(who.size());
            std::vector<int> after(who.size(), 0);
            if (bad) {
                for (Slot& slot : slots) slot = Slot{};
            } else {
                const bool was = near;
                Pass pass = cut(all, who, slots, heard.seen, heard.sure, limits, steps);
                near = was || pass.tied;
                rounded += near && !was;
                bool whole = held <= 2;
                if (who.size() == 1 && slots[0].neural >= 0) {
                    const int known = std::min(slots[0].k, there[0]);
                    More& m = more[size_t(who[0])];
                    pass.counts[0] = stay(all[size_t(who[0])], m, known, heard, alone, free, ask, want.later);
                    cuts += pass.counts[0] < known;
                    whole &= pass.counts[0] == slots[0].k && m.before < 0;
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
                        for (int j = 0; j < slot.k; ++j)
                            checked[i].push_back(slot.copy ? uint32_t(slot.is.tokens[j]) : slot.told[size_t(j)]);
                        copies += slot.k > 0 && slot.copy;
                        tables += slot.k > 0 && !slot.copy, tabled += slot.k > 0 && !slot.copy ? size_t(slot.k) : 0;
                        continue;
                    }
                    const auto from = heard.tokens.begin() + slot.neural * deepest;
                    checked[i].assign(from, from + std::min(slot.k, there[i]));
                    const int pos = std::max(0, limits.places - 1 - r.next_pos), gen = std::max(0, r.left - 1);
                    // 5333 to 5360: a copy with changes goes on behind the drafter's tokens.
                    More& m = more[size_t(who[i])];
                    if (alone && lone.whole && slot.k > 0 && m.before < 0) {
                        const double ms = extra_us(r) * 0.001;
                        const Words& ahead = checked[i];
                        const auto is = copy_of(r, m).propose(
                            std::min({ds41::kv_layout::kMaxCopyK, pos, gen, batch - 1}) - slot.k,
                            reinterpret_cast<const int32_t*>(ahead.data()), slot.k);
                        double holds = 1;
                        for (int j = 0; j < slot.k; ++j) holds *= std::clamp(double(heard.sure[size_t(j)]), 0.0, 1.0);
                        const int own = slot.k;
                        const int length = length_of(is, m.c1.neural_rate(own, prices, ms), holds, 0.0,
                                                     prices.primary_ms(own),
                                                     [&](int added) { return prices.primary_ms(own + added); });
                        if (length > 0) {
                            after[i] = length, used += length, ++tails_edited, m.depth = -1;
                            checked[i].insert(checked[i].end(), is.token, is.token + length);
                            continue;
                        }
                    }
                    // 3764: a sampled tree has its own bound, and here the tree has all drafts that stayed.
                    int bound = 8;
                    if (who.size() == 1 && r.temperature > 0)
                        bound = ds41::routing::sam_chain_k_limit(slot.k, slot.drafted, std::min(8, limits.rows),
                                                                 int(more[size_t(who[i])].side.size()),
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
            in.insert(in.end(), answer.begin(), answer.end());
            want.near = near, want.heard = answer[0], want.fits &= want.heard;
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
            if (!again && below(40) == 0 && who.size() + idle.size() < size_t(std::min(64, limits.rows))) {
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
            const int fit = below(30) ? 99 : below(16); // there may be no pages for all of them
            in.push_back(uint32_t(fit));
            Want ready;
            ready.play = play, ready.near = near, ready.drafts.resize(64), ready.side = {0};
            for (size_t i = 0; i < who.size(); ++i)
                ready.drafts[size_t(who[i])] = checked[i], drafts += checked[i].size();
            const More& first = more[size_t(who[0])];
            const bool beside = now == who && after[0] == 0 && first.before >= 0 && fit >= int(checked[0].size());
            if (beside) {
                ready.side = {uint32_t(first.side.size()), uint32_t(first.before)};
                ready.side.insert(ready.side.end(), first.side.begin(), first.side.end());
                ++sides;
            }
            wants.push_back(ready);
            if (again) {
                for (const int slot : who) { // what the tables learnt stays
                    all_before[size_t(slot)].tables = all[size_t(slot)].tables;
                    all_before[size_t(slot)].learnt = all[size_t(slot)].learnt;
                }
                all = std::move(all_before), more = std::move(more_before), ++twice;
                continue;
            }
            if (late >= 0) {
                Request& r = all[size_t(late)];
                More& m = more[size_t(late)];
                const uint32_t token = m.said < m.script.size() ? m.script[m.said++] : next_token(r);
                in.insert(in.end(), {5, uint32_t(late), more[size_t(late)].id, 0, 0, 0, 0, 1, token, 1, token, 0});
                in.insert(in.end(), {2, uint32_t(late), 1, token});
                r.text.push_back(token), r.index->append(int32_t(token)), ++r.next_pos;
                more[size_t(late)].there = --r.left > 0;
            }
            for (size_t i = 0; i < who.size(); ++i) {
                Request& r = all[size_t(who[i])];
                More& m = more[size_t(who[i])];
                if (after[i] < 0) continue; // what began meanwhile runs in the next pass
                Slot& slot = slots[i];
                if (!checked[i].empty() && (fit < 99 || below(50) == 0)) // there were no pages for all of them
                    fewer(i, fit < 99 ? fit : below(int(checked[i].size())));
                slot.k = std::min(slot.k, int(checked[i].size()) - after[i]);
                const int count = int(checked[i].size()), base_pos = r.next_pos;
                int accepted = 0;
                while (accepted < count && checked[i][size_t(accepted)] == truth[i][size_t(accepted)]) ++accepted;
                Words chosen, tokens;
                for (int j = 0; j <= count; ++j)
                    chosen.push_back(j <= accepted || below(2) ? truth[i][size_t(j)] : uint32_t(below(r.kinds)));
                const bool fails = below(300) == 0;
                // The branch runs only with all drafts, and it is taken where the text goes on with its tokens.
                const int limbs = beside && count == m.depth && below(20) ? int(m.side.size()) : 0;
                int on = 0;
                if (limbs && accepted == m.before)
                    while (on < limbs && m.side[size_t(on)] == truth[i][size_t(accepted + on)]) ++on;
                if (!fails) tokens.assign(truth[i].begin(), truth[i].begin() + std::min(accepted + 1 + on, r.left));
                if (fails) chosen.assign(chosen.size(), kNone);
                const int emitted = int(tokens.size()), own = std::min(accepted, slot.k);
                const int won = std::max(0, emitted - (accepted + 1)); // 5661: the rows of the branch that stay
                taken += won > 0;
                // Where the rows went. The last layer is missing now and then, and so are all or the last rows.
                Words experts;
                const int near_ones = 8 + below(40);
                for (int row = 0; row < count + 1 + limbs; ++row)
                    for (int layer = 0; layer < ds41::routing::taps; ++layer) {
                        const int from = below(300) + (layer == 3 && below(15) == 0 ? 1000 : 0);
                        for (int j = 0; j < ds41::kTopK; ++j)
                            experts.push_back(from >= 1000 ? kNone : uint32_t(below(4) ? (j * 7 + row) % near_ones
                                                                                       : (from + 13 * j) % 384));
                    }
                if (below(4) == 0) experts.resize(24 * size_t(below(count + 2 + limbs)));
                // 5793 to 5815
                const auto keep = [&](uint32_t token, int row) {
                    if (24 * size_t(row + 1) > experts.size()) return;
                    uint16_t ids[ds41::routing::taps][ds41::kTopK];
                    uint8_t mask = 0;
                    for (int layer = 0; layer < ds41::routing::taps; ++layer)
                        for (int j = 0; j < ds41::kTopK; ++j) {
                            const uint32_t id = experts[size_t(24 * row + ds41::kTopK * layer + j)];
                            ids[layer][j] = uint16_t(id);
                            if (id != kNone && j == 0) mask |= uint8_t(1 << layer);
                        }
                    m.routes->commit(int32_t(token), ids, mask);
                };
                for (int j = 0; j < std::min(emitted, accepted + 1); ++j)
                    keep(j ? checked[i][size_t(j - 1)] : r.text.back(), j);
                for (int j = 0; j < won; ++j) keep(m.side[size_t(j)], count + 1 + j);
                in.insert(in.end(), {5, uint32_t(who[i]), m.id, uint32_t(count), 0, uint32_t(limbs), won > 0});
                put(in, chosen), put(in, tokens), put(in, experts);
                in.insert(in.end(), {2, uint32_t(who[i])});
                put(in, tokens);
                for (const uint32_t token : tokens) r.text.push_back(token), r.index->append(int32_t(token));
                m.said += tokens.size(), longest = std::max(longest, checked[i].size());
                // 5650 to 5845
                m.miss.clear();
                if (count > 0 && accepted < count && emitted > 0 && !won)
                    m.miss.record_multi(reinterpret_cast<const int32_t*>(chosen.data()) + accepted + 1, nullptr,
                                        std::min(4, count - accepted), base_pos + accepted + 1, 7, r.temperature,
                                        m.top_p, m.top_k);
                r.last_accepted = count > 0 && emitted > 0 ? own + won : 0;
                if (slot.neural >= 0 && slot.survivals > 0 && emitted > 0)
                    r.score.observe(slot.survival, slot.survivals, slot.k, own);
                if (emitted > 0 && slot.copy && slot.k > 0) {
                    r.copies.observe_wide(slot.k, own);
                    if (alone && !bad) m.c1.observe_pld_step(slot.k, own);
                } else if (emitted > 0 && (slot.told.empty() || slot.k == 0)) { // 5841 and 5921
                    const float cont = ds41::ytree_p28a::YTreeForkContConfig{}.effective_cont_row_ms(
                        float(times.fork_row_ms));
                    const double ms = limbs // 5327
                        ? double(times.renewal_cost_us(base_pos, cont).step_us(count, 1, limbs - 1)) / 1000
                        : times.step_ms(count + 1, 0, base_pos);
                    if (slot.k > 0) r.copies.observe_narrow(emitted, ms);
                    if (alone && !bad)
                        m.c1.observe_neural_step(
                            slot.k, own, emitted, m.c1.modeled_primary_ms(prices, count, 0.001 * extra_us(r)), 5,
                            config);
                }
                // 6094 to 6151
                if (m.depth >= 0 && count == m.depth && after[i] == 0 && limbs == int(m.side.size()))
                    m.earned.observe_step(costs, emitted, m.emit, m.ms, m.sampled), ++kept;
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
            Words asks, wanted;
            if (word()) for (int j = 0; j < 3; ++j) asks.push_back(word());
            const Later& later = want.later;
            if (later.wanted) wanted = {uint32_t(later.before), later.token, uint32_t(later.wanted)};
            const bool fits = want.heard ? word() : false;
            if (same && asks != wanted) how = "a question of" + show(wanted) + " and not of" + show(asks);
            if (same && asks == wanted && fits != want.fits) how = "an answer that fits, or doesn't";
            same &= asks == wanted && fits == want.fits;
        } else {
            for (size_t slot = 0; slot < want.drafts.size(); ++slot) {
                Words list(std::min(word(), 17u));
                for (uint32_t& token : list) token = word();
                if (same && list != want.drafts[slot])
                    how = "slot " + std::to_string(slot) + " has the drafts" + show(want.drafts[slot]) + " and not"
                        + show(list);
                same &= list == want.drafts[slot];
            }
            Words side{word()};
            for (size_t j = 0; side[0] && j < std::min(side[0], 9u) + 1; ++j) side.push_back(word());
            if (same && side != want.side) how = "a branch of" + show(want.side) + " and not of" + show(side);
            same &= side == want.side;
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
                "%zu from the tables with %zu drafts, which had more to learn %zu times, "
                "%zu drafts, %zu cuts, %zu tails, %zu changes before a pass, %zu plans twice; %zu greedy trees, %zu "
                "with fewer drafts, %zu with eight, %zu drawn trees, %zu with eight in place of a tree, %zu went as "
                "planned; %zu branches, %zu of more tokens, %zu questions, %zu branches in a pass, %zu taken; %zu "
                "shares that are nearly ties, %zu plays with another choice, %zu answers after it; %zu texts with "
                "changes, %zu copies of them in place of the drafter with %zu drafts and %zu behind it, %zu drafts at "
                "most; exit %d: %zu wrong\n",
                requests, longs, passes, lonely, two, copies, tables, tabled, behind, drafts, cuts, tails, changed, twice, planned, shorter,
                eights, trees, instead, kept, branches, longer, questions, sides, taken, rounded, others, skipped,
                scripts, fronts, fronted, tails_edited, longest, status, wrong);
    return wrong != 0;
}
