// Compares `alone` with the C++ that it replaces, by way of the program `alone_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/alone_diff.cpp -o alone_diff && ./alone_diff COUNT SEED ./alone_run
//
// `C1AdaptiveDepthState` is the C++ itself, with the prices that it has without any setting. COUNT is the number of
// passes, and each request goes on for some hundreds of them. The C++ counts in floats, and `alone` in whole numbers: a
// choice may differ where both sides are as good as each other. That is counted, and it is wrong if they differ by more
// than a millionth.
//
// `keep` is compared with `dual_conf_prefix_limit`, with numbers of all kinds, and `extra_of` with `floor_us` at each
// place up to 140000. The lengths of copies with changes are compared with `best_length`, called as in
// `step_locked_tp4`. `go_on` is compared with `propose_for_tail` for a tail that has the drafts, with the room and the
// least length that `step_locked_tp4` gives it.
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_request_spec_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
std::mt19937_64 rng;
int below(int n) { return int(rng() % uint64_t(n)); }
float some() { return float(rng() >> 40) / float(1 << 24); }
uint32_t bits(float value) { uint32_t out; std::memcpy(&out, &value, 4); return out; }
struct Want { int kind, value; double margin; };

// A number as the drafter gives it, and now and then one that is none.
float number() {
    const float strange[] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -1.0f,
                             -0.0f, 1.5f, 0.0f, 1.0f, 1e-30f};
    return below(60) == 0 ? strange[below(8)] : below(3) ? 0.5f + some() / 2 : some();
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    const ds41::c1::C1AdaptConfig config{};
    const ds41::c1::TreeCostV2Config prices{};
    const ds41::StaticSpecCostTable times{};
    std::vector<uint32_t> in;
    std::vector<Want> asked;
    const auto say = [&in](int command, int one, int two, int three, int extra) {
        in.insert(in.end(), {uint32_t(command), uint32_t(one), uint32_t(two), uint32_t(three), uint32_t(extra)});
    };
    ds41::c1::C1AdaptiveDepthState state;
    size_t requests = 0, deep = 0, copies = 0, fronts = 0, tails = 0;
    int most_edited = 0;
    int right = 80, copied = 80, position = 0;
    for (size_t i = 0; i < count; ++i) {
        if (i == 0 || below(500) == 0) {
            say(0, 0, 0, 0, 0);
            state.reset(5);
            right = 40 + below(61), copied = 40 + below(61), position = below(3) ? below(9000) : below(1 << 18);
            ++requests;
        }
        if (below(40) == 0) right = 40 + below(61), copied = 40 + below(61);
        const int extra = int(times.floor_us(position) - times.floor_us(0));
        const int most = below(20) ? 8 : below(9);
        const int depth = state.select_neural_width(config, prices, 5, most, extra * 0.001, times.draft_per_k_ms);
        const auto time = [&](int drafts) { return state.modeled_primary_ms(prices, drafts, extra * 0.001); };
        const double margin = state.neural_surv.expected_emit(8, 0.8, 2) / (time(8) + 0.25)
            / (state.neural_surv.expected_emit(7, 0.8, 2) / time(7)) / (state.m9_tested ? 1.0 : 1.05) - 1;
        say(1, most, 0, 0, extra);
        asked.push_back({1, depth, margin});
        deep += depth == 8;
        int taken = 0;
        if (depth > 0 && below(3) == 0) {
            ds41::pld::PldResult copy{};
            copy.count = uint8_t(below(4) ? depth : below(depth + 1));
            copy.match_len = uint8_t(below(2) ? 4 + below(8) : 4 + below(61));
            const auto is = state.select_pld_draft(copy, depth, config, prices, extra * 0.001, times.draft_ms(depth));
            say(2, copy.count, copy.match_len, depth - 1, extra);
            taken = is.use_pld ? is.chosen_k : 0;
            asked.push_back({2, taken, is.neural_rate > 0
                ? is.pld_rate / is.neural_rate / (copy.count < depth ? 1.05 : 1.0) - 1 : 1});
        }
        // Copies with changes, which `state` doesn't learn from: how many tokens are taken in place of the drafter's,
        // and how many behind them.
        if (below(3) == 0) {
            const bool front = below(2);
            const int own = 1 + below(8), given = below(16 - (front ? 0 : own));
            ds41::edit_copy::Draft copy{};
            std::vector<uint32_t> chances;
            for (copy.n = 0; copy.n < given; ++copy.n) {
                const uint32_t one = below(20) == 0 ? (below(2) ? 1u << 30 : 0) : below(8) ? (1u << 30) - below(1 << 26)
                                                                                           : below(1 << 30);
                chances.push_back(one & ~63u), copy.p[copy.n] = float((one & ~63u) / 1073741824.0); // no rounding
            }
            const uint32_t all = below(9) ? (1u << 30) - below(1 << 29) : below(1 << 30);
            const double kv = extra * 0.001, rate = state.neural_rate(own, prices, kv), holds = all / 1073741824.0;
            const double other = kv - ds41::edit_copy::drafter_ms(4, own);
            const double chain = front ? 1.0 : holds, tokens = front ? 1.0 - ds41::edit_copy::kFrontMargin : 0.0;
            const double before = front ? 0.0 : prices.primary_ms(own);
            const auto time = [&](int n) { return front ? prices.primary_ms(n) + other : prices.primary_ms(own + n); };
            const int length = ds41::edit_copy::best_length(copy, rate, chain, tokens, before, time);
            // The gains of the two best lengths, which may be as good as each other.
            double reach = chain, brings = tokens, best = 0, second = -1e9;
            for (int n = 1; n <= copy.n; ++n) {
                brings += reach *= copy.p[n - 1];
                const double gain = brings - rate * (time(n) - before);
                if (gain > best) second = best, best = gain; else second = std::max(second, gain);
            }
            say(front ? 8 : 9, copy.n, own, front ? 0 : int(all), extra);
            in.insert(in.end(), chances.begin(), chances.end());
            asked.push_back({front ? 8 : 9, length, best - second});
            fronts += front && length, tails += !front && length, most_edited = std::max(most_edited, length);
        }
        const int drafted = taken ? taken : depth;
        int accepted = 0;
        while (accepted < drafted && below(100) < (taken ? copied : right)) ++accepted;
        if (taken) {
            state.observe_pld_step(taken, accepted);
            say(4, taken, accepted, 0, 0);
            ++copies;
        } else {
            const int tokens = below(100) ? accepted + 1 : below(accepted + 2);
            const int all = below(4) ? depth : depth + below(16 - depth);
            state.observe_neural_step(depth, accepted, tokens, time(all), 5, config);
            say(3, depth, accepted, tokens, extra);
            in.push_back(uint32_t(all));
        }
        position += accepted + 1;
    }
    for (int place = 0; place <= 140000; ++place) {
        say(5, place, 0, 0, 0);
        asked.push_back({5, int(times.floor_us(place) - times.floor_us(0)), 1});
    }
    size_t cuts = 0, chains = 0;
    ds41::routing::DualConfCutoffConfig cutoff{};
    cutoff.enabled = true;
    cutoff.canonicalize();
    for (size_t i = 0; i < count / 4; ++i) {
        const int drafts = below(9);
        const float near = std::nextafter(0.7f, 1.0f), warm[] = {0.0f, 0.3f, 0.6f, 0.7f, 0.700001f, 0.70001f, 1.0f, near,
            std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -0.5f};
        const float temperature = below(3) ? some() : warm[below(11)];
        float sure[8];
        double first[8];
        for (int j = 0; j < drafts; ++j) sure[j] = number(), first[j] = number();
        int kept = drafts;
        if (cutoff.temp_eligible(temperature) && drafts >= 2) kept = dual_conf_prefix_limit(drafts, sure, first, cutoff);
        double all = 1, margin = 1;
        for (int j = 0; j < drafts; ++j) all *= std::clamp(double(sure[j]), 0.0, 1.0), margin = std::min(margin, std::fabs(all / 0.2 - 1));
        say(6, drafts, int(bits(temperature)), 0, 0);
        for (int j = 0; j < drafts; ++j) in.push_back(bits(sure[j]));
        for (int j = 0; j < drafts; ++j) in.push_back(bits(float(first[j])));
        asked.push_back({6, kept, margin});
        cuts += kept < drafts;
    }
    for (size_t i = 0; i < count / 40; ++i) {
        std::vector<int32_t> text(below(4) ? below(300) : below(9)), drafts(below(9)), tail;
        const int kinds = 1 + below(12), most = below(5) ? 8 : below(12), rows = below(4) ? 20 : below(6);
        for (auto& token : text) token = below(kinds);
        // The drafts are often what stands somewhere in the text, so that a copy goes on after them.
        const int from = text.size() > 20 ? below(int(text.size()) - 12) : 0;
        if (text.size() > 20) for (int j = 0; j < 12; ++j) text[text.size() - 1 - j] = text[from + 11 - j];
        for (size_t j = 0; j < drafts.size(); ++j)
            drafts[j] = text.size() > 20 && below(12) ? text[std::min(text.size() - 1, from + 12 + j)] : below(kinds);
        const int drafted = int(drafts.size());
        const int room = std::min(4, std::min(std::max(0, std::min(8, most) - drafted), rows));
        ds41::pld::PldResult found{};
        if (drafted > 0 && room >= 2) {
            const auto index = std::make_unique<ds41::pld::PromptLookup>();
            index->append_batch(text.data(), text.size());
            tail.assign(text.end() - std::min<size_t>(65, text.size()), text.end());
            tail.insert(tail.end(), drafts.begin(), drafts.end());
            found = index->propose_for_tail(tail.data(), tail.size(), room);
        }
        const int taken = found.count >= 2 ? found.count : 0;
        say(7, drafted, most, rows, int(text.size()));
        in.insert(in.end(), drafts.begin(), drafts.end());
        in.insert(in.end(), text.begin(), text.end());
        asked.push_back({7, taken, 1});
        for (int j = 0; j < 4; ++j) asked.push_back({8, j < taken ? found.tokens[j] : 0, 1});
        chains += taken > 0;
    }
    const std::string name = "/tmp/alone_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    std::vector<uint32_t> got(asked.size() + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = got.size() != asked.size() || status, others = 0;
    for (size_t i = 0; i < std::min(got.size(), asked.size()); ++i) {
        if (int(got[i]) == asked[i].value) continue;
        ++others;
        if (std::fabs(asked[i].margin) > 1e-6 && wrong++ < 5)
            std::printf("question %zu of kind %d: the C++ has %d, not %d, with a margin of %g\n", i, asked[i].kind,
                        asked[i].value, int(got[i]), asked[i].margin);
    }
    std::printf("%zu requests, %zu passes, %zu with eight drafts, %zu with a copy; %zu cuts, %zu copies after drafts; "
                "%zu copies with changes in place of the drafter and %zu behind it, with %d tokens at most; "
                "%zu questions, %zu with another answer; exit %d: %zu wrong\n", requests, count, deep, copies, cuts,
                chains, fronts, tails, most_edited, asked.size(), others, status, wrong);
    return wrong != 0;
}
