// Compares `alone` with the C++ that it replaces, by way of the program `alone_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/alone_diff.cpp -o alone_diff && ./alone_diff COUNT SEED ./alone_run
//
// `C1AdaptiveDepthState` is the C++ itself, with the prices that it has without any setting. COUNT is the number of
// passes, and each request goes on for some hundreds of them. The C++ counts in floats, and `alone` in whole numbers: a
// choice may differ where both sides are as good as each other. That is counted, and it is wrong if they differ by more
// than a millionth.
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_request_spec_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
std::mt19937_64 rng;
int below(int n) { return int(rng() % uint64_t(n)); }
struct Want { int kind, value; double margin; };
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
    size_t requests = 0, deep = 0, copies = 0;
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
        const int drafted = taken ? taken : depth;
        int accepted = 0;
        while (accepted < drafted && below(100) < (taken ? copied : right)) ++accepted;
        if (taken) {
            state.observe_pld_step(taken, accepted);
            say(4, taken, accepted, 0, 0);
            ++copies;
        } else {
            const int tokens = below(100) ? accepted + 1 : below(accepted + 2);
            state.observe_neural_step(depth, accepted, tokens, time(depth), 5, config);
            say(3, depth, accepted, tokens, extra);
        }
        position += accepted + 1;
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
    std::printf("%zu requests, %zu passes, %zu with eight drafts, %zu with a copy; %zu questions, %zu with another "
                "answer; exit %d: %zu wrong\n", requests, count, deep, copies, asked.size(), others, status, wrong);
    return wrong != 0;
}
