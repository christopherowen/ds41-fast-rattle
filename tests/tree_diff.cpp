// Compares `tree` with the C++ that it replaces, by way of the program `tree_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/tree_diff.cpp -o tree_diff && ./tree_diff COUNT SEED ./tree_run
//
// `select_verify_k_linear`, `plan_greedy_adapt_k_v2`, `plan_opt_tree` and `should_choose_linear_k8` are the C++ itself,
// put together as in 12_step_tp4.cuh, lines 3892 to 3925. They count in doubles, and `tree` in whole numbers. So where
// two trees are as good as each other, the two may choose differently: that is counted, and it is wrong if a choice was
// not that close, by 2e-6 of what is compared.
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_c1_routing_tree.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using namespace ds41::c1;
using Words = std::vector<uint32_t>;
constexpr double nearly = 2e-6;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
float some() { return float(rng() >> 40) / float(1 << 24); }
uint32_t bits_of(float x) { uint32_t bits; std::memcpy(&bits, &x, 4); return bits; }

struct Asked {
    int n;
    bool free, alone, tested;
    double tps, kv;
    std::vector<int> tokens, seconds;
    std::vector<float> conf, p1, p2;
};
struct Choice { int k = 0, before = -1; bool close = false; double ms = 0; };

float chance(int manner, float good) {
    static const float odd[] = {0.0f, -0.0f, 1.0f, 1e-30f, 1e-5f, 1 - 1e-5f, 1e-9f, 0.5f, 0.99999994f, 1.0000001f};
    if (manner == 0) return odd[below(10)];
    if (manner == 1) return some();
    if (manner == 2) return 0.25f * float(below(5));
    return 1 - (1 - good) * 2 * some() * some();
}

bool tie(double a, double b) { return std::abs(a - b) <= nearly * std::max(1.0, std::abs(a)); }

// The depth of the line by rate, and whether another one was as good.
int line(const Asked& a, const TreeCostV2Config& cost, bool* close) {
    const bool tested = a.tested || !a.alone;
    const int k = a.alone ? select_verify_k_linear(a.n, a.conf.data(), cost, a.kv, nullptr, a.tested, 8)
                          : ds41::routing::plan_greedy_adapt_k_v2(a.n, a.conf.data(), cost, a.kv);
    double reach = 1, emit = 1, best = 1 / (cost.primary_ms(0) + a.kv);
    for (int j = 1; j <= a.n; ++j) {
        const float c = a.conf[j - 1];
        reach *= std::isfinite(c) ? std::min(1.0, std::max(0.0, double(c))) : 0.0;
        emit += reach;
        const double rate = emit / (cost.primary_ms(j) + a.kv), need = best * (j == 8 && !tested ? 1.05 : 1.0);
        if (tie(rate / need, 1)) *close = true;
        if (rate > need) best = rate;
    }
    return k;
}

Choice choose(const Asked& a, const TreeCostV2Config& cost, OptTreePlan* plan) {
    Choice c;
    std::vector<double> p1(a.p1.begin(), a.p1.end()), p2(a.p2.begin(), a.p2.end());
    p1.resize(8), p2.resize(8);
    std::vector<float> conf = a.conf;
    conf.resize(8);
    bool ok[8]{};
    // The C++ gives a token that is less likely than this the chance of one with 0.00001.
    for (int j = 0; j < a.n; ++j) ok[j] = a.seconds[j] >= 0 && a.seconds[j] != a.tokens[j] && a.p2[j] >= 0x1p-30f;
    const int shipped = line(a, cost, &c.close);
    *plan = plan_opt_tree(a.n, conf.data(), p1.data(), p2.data(), ok, a.free, 8, a.tps, cost, a.kv, nullptr,
                          kOptTreeWeights, shipped);
    double all = 1;
    for (int j = 0; j < shipped; ++j) all *= a.conf[j];
    if (shipped >= 5 && tie(all, 0.4)) c.close = true;
    if (!plan->valid) {
        c.k = shipped;
        c.ms = cost.primary_ms(shipped) + a.kv;
        return c;
    }
    c.k = plan->k;
    c.before = plan->num_forks ? plan->fork_depth[0] : -1;
    c.ms = plan->expected_ms;
    double emit = 0, ms = 1;
    if (a.alone && should_choose_linear_k8(plan->q, a.n, plan->expected_emit, plan->expected_ms, cost, a.kv, nullptr,
                                           a.tested, &emit, &ms)) {
        c = {8, -1, c.close, ms};
    }
    if (a.alone && a.n == 8 && tie(emit / ms / (plan->expected_emit / plan->expected_ms) / (a.tested ? 1 : 1.05), 1))
        c.close = true;
    return c;
}

// What a tree is worth after its time is paid.
double worth(const Asked& a, const TreeCostV2Config& cost, const OptTreePlan& plan, int k, int before) {
    double reach = 1, emit = 1;
    for (int j = 0; j < k; ++j) {
        if (j == before) emit += reach * plan.s[j];
        emit += reach *= plan.q[j];
    }
    return emit - a.tps * 0.001 * (cost.primary_ms(k) + a.kv + (before >= 0 ? cost.sibling_ms : 0));
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    const TreeCostV2Config cost = TreeCostV2Config::from_env();
    Words in;
    std::vector<Asked> asked;
    for (size_t i = 0; i < count; ++i) {
        Asked a;
        a.n = below(3) ? 5 + int(below(4)) : int(below(9));
        a.free = below(6), a.alone = below(4), a.tested = below(2);
        const uint32_t pace = 21990233 + uint32_t(below(4) ? below(175921860) : below(2) * 175921859);
        const uint32_t extra = below(3) ? 0 : uint32_t(below(93001));
        a.tps = pace / 1099511.627776, a.kv = extra / 1000.0;
        const int manner = int(below(12));
        const float good = 0.3f + 0.7f * some();
        for (int j = 0; j < a.n; ++j) {
            const bool odd = manner == 3 && below(9) == 0;
            a.conf.push_back(odd ? NAN : chance(manner, good));
            a.p1.push_back(odd && below(2) ? -1.0f : chance(manner, good));
            a.p2.push_back(manner < 3 ? chance(manner, good) : std::max(0.0f, 1 - a.p1[j]) * some());
            a.tokens.push_back(int(below(129280)));
            a.seconds.push_back(below(12) == 0 ? -1 : below(12) == 0 ? a.tokens[j] : int(below(129280)));
            if (a.seconds[j] < 0) a.p2[j] = 0;
        }
        in.insert(in.end(), {uint32_t(a.free), uint32_t(a.alone), uint32_t(a.tested), pace, extra, uint32_t(a.n)});
        for (int j = 0; j < a.n; ++j)
            in.insert(in.end(), {uint32_t(a.tokens[j]), bits_of(a.conf[j]), bits_of(a.p1[j]), uint32_t(a.seconds[j]),
                                 bits_of(a.p2[j]), uint32_t(below(129280)), bits_of(some())});
        asked.push_back(a);
    }
    const std::string name = "/tmp/tree_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    size_t branches = 0, eights = 0, kept = 0, other = 0, wrong = 0;
    double farthest = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t out[3];
        if (std::fread(out, 4, 3, program) != 3) {
            std::printf("the program ended at case %zu\n", i);
            return 1;
        }
        const Asked& a = asked[i];
        OptTreePlan plan;
        const Choice c = choose(a, cost, &plan);
        const int k = int(out[0]), before = int(out[1]) - 1;
        branches += c.before >= 0, eights += c.k == 8, kept += !plan.valid;
        const double ms = cost.primary_ms(k) + a.kv + (before >= 0 ? cost.sibling_ms : 0);
        bool good = std::abs(ms * 1000 - out[2]) < 0.01;
        if (k != c.k || before != c.before) {
            ++other;
            double off = c.close ? 0 : 1;
            if (!c.close && plan.valid && k < 8 && c.k < 8)
                off = worth(a, cost, plan, c.k, c.before) - worth(a, cost, plan, k, before);
            farthest = std::max(farthest, off);
            good = good && off <= nearly;
        }
        if (!good && ++wrong <= 8)
            std::printf("case %zu: %d drafts, branch %d, %u us; the C++ has %d, %d, %.3f ms (valid %d, n %d)\n", i, k,
                        before, out[2], c.k, c.before, c.ms, plan.valid, a.n);
    }
    pclose(program);
    std::remove(name.c_str());
    std::printf("%zu cases, %zu with a branch, %zu with eight drafts, %zu that keep the line; %zu near ties chosen "
                "differently, worse by up to %.1e; %zu wrong\n", count, branches, eights, kept, other, farthest, wrong);
    return wrong != 0;
}
