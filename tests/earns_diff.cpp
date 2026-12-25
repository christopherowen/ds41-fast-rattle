// Compares `earns` with the C++ that it replaces, by way of the program `earns_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/earns_diff.cpp -o earns_diff && ./earns_diff COUNT SEED ./earns_run
//
// `TreeRenewalState` is the C++ itself, called as in 12_step_tp4.cuh, lines 6096 to 6150. It counts in doubles, and
// `earns` in whole numbers: a difference of more than one part in 4 million is wrong.
#include "ds41_c1_tree_cost_v2.hpp"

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
uint64_t below(uint64_t n) { return rng() % n; }
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env();
    std::vector<uint32_t> in;
    std::vector<double> want;
    size_t least = 0, most = 0, low = 0, high = 0;
    for (size_t i = 0; i < count; ++i) {
        ds41::c1::TreeRenewalState state;
        state.reset(cost);
        const auto tell = [&] {
            const double tps = state.current_hurdle_tps(cost), bias = state.current_bias_ratio(cost);
            least += tps == cost.min_tps, most += tps == cost.max_tps, low += bias == cost.bias_lo,
                high += bias == cost.bias_hi;
            want.push_back(tps * 1099511.627776);
        };
        const uint32_t passes = uint32_t(below(below(4) ? 12 : 60)), manner = uint32_t(below(5));
        in.push_back(passes);
        tell();
        for (uint32_t j = 0; j < passes; ++j) {
            const uint32_t tokens = uint32_t(manner == 0 ? 1 : manner == 1 ? 9 : below(20) ? 1 + below(9) : 0);
            uint32_t time = uint32_t(20000 + below(manner == 2 ? 300000 : 25000));
            if (below(30) == 0) time = uint32_t(below(3) ? below(8000) : below(2) * 4000000000u);
            const bool plans = below(5) != 0;
            uint64_t hoped = (1ull << 30) + (manner == 3 ? below(1ull << 29) : below(8ull << 30));
            if (below(20) == 0) hoped = below(3) ? below((1ull << 30) + 4000) : (1ull << 30) + 1072 + below(4);
            in.insert(in.end(), {tokens, time, uint32_t(plans), uint32_t(hoped), uint32_t(hoped >> 32)});
            state.observe_step(cost, int(tokens), double(hoped) / double(1ull << 30), time / 1000.0, plans);
            tell();
        }
    }
    const std::string name = "/tmp/earns_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    size_t wrong = 0;
    double farthest = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        uint32_t got;
        if (std::fread(&got, 4, 1, program) != 1) {
            std::printf("the program ended at answer %zu\n", i);
            return 1;
        }
        const double off = std::abs(got - want[i]) / want[i];
        farthest = std::max(farthest, off);
        if (off > 2.5e-7 && ++wrong <= 8) std::printf("answer %zu is %u; the C++ has %.3f\n", i, got, want[i]);
    }
    uint32_t more;
    if (std::fread(&more, 4, 1, program) == 1) ++wrong;
    pclose(program);
    std::remove(name.c_str());
    std::printf("%zu requests, %zu answers: %zu at the least rate, %zu at the most, %zu and %zu where the promises were "
                "far too high or low; off by up to %.1e; %zu wrong\n", count, want.size(), least, most, low, high,
                farthest, wrong);
    return wrong != 0;
}
