// Compares `habits` with the C++ that it replaces, by way of the program `habits_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/habits_diff.cpp -o habits_diff && ./habits_diff COUNT SEED ./habits_run
//
// `RunScore`, `AdaptiveWideCopyPolicy` and `copy_survival` are the C++ itself. They count in floats, and `habits` in whole
// numbers. A length of a copy may differ where two are as good as each other: that is counted, and it is wrong if they
// differ by more than 2e-6.
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
using Policy = ds41::AdaptiveWideCopyPolicy;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
float some() { return float(rng() >> 40) / float(1 << 24); }
constexpr double kOne = 1073741824.0;

enum Kind { kMean, kChoice, kChance };
struct Want { Kind kind; double value; int there, most, at; Policy policy; };

// Tokens for each millisecond with so many of a copy, or what passes without one have to bring.
double rate(const Policy& policy, int count, int at) {
    if (count < 2) return policy.narrow_rate() * 1.05;
    double tokens = 1;
    for (int k = 1; k <= count; ++k) tokens += policy.blended_survival(k, at);
    return tokens / ds41::TwoBandHorizonCost{}.step_ms(1 + count, at, false);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    std::vector<Want> asked;
    ds41::adapt_blk::RunScore score;
    Policy policy;
    size_t requests = 0, learnt = 0;
    int right = 50, manner = 0;
    for (size_t i = 0; i < count; ++i) {
        if (below(2000) == 0) {
            in.push_back(0);
            score = {}, policy = Policy();
            right = int(below(101)), manner = int(below(4));
            ++requests;
        }
        const int at = below(3) ? int(below(9000)) : below(2) ? 20480 - 5 + int(below(10)) : int(below(1 << 20));
        const int what = int(below(5));
        if (what == 0) {
            const int drafted = int(below(10)), checked = int(below(10)), accepted = int(below(checked + 2));
            std::vector<float> chances;
            Words parts;
            float all = 1;
            for (int j = 0; j < drafted; ++j) {
                all *= manner == 0 ? 0.25f * float(below(5)) : 1 - some() * some() * (manner == 1 ? 0.2f : 1.0f);
                const float p = manner == 3 ? some() * 1.1f : all;
                chances.push_back(p);
                parts.push_back(uint32_t(std::min(p * 1073741824.0f, 4294967040.0f)));
            }
            score.observe(chances.data(), drafted, checked, accepted);
            in.insert(in.end(), {1, uint32_t(checked), uint32_t(accepted), uint32_t(drafted)});
            in.insert(in.end(), parts.begin(), parts.end());
            asked.push_back({kMean, score.value, drafted, checked, accepted, policy});
            ++learnt;
        } else if (what == 1) {
            const int proposed = below(20) ? int(below(9)) : int(below(100));
            int accepted = 0;
            while (accepted < proposed && int(below(100)) < right) ++accepted;
            if (below(30) == 0) accepted += int(below(3));
            policy.observe_wide(proposed, accepted);
            in.insert(in.end(), {2, uint32_t(proposed), uint32_t(accepted)});
        } else if (what == 2) {
            const uint32_t tokens = below(20) ? uint32_t(below(9)) : uint32_t(below(65));
            const uint32_t time = below(50) ? 20000 + uint32_t(below(120000)) : 0;
            policy.observe_narrow(int(tokens), time * 0.001);
            in.insert(in.end(), {3, tokens, time});
        } else if (what == 3) {
            const int there = int(below(9)), most = int(below(12));
            const auto is = policy.choose(there, at, 4 + int(below(61)), most);
            in.insert(in.end(), {4, uint32_t(there), uint32_t(most), uint32_t(at)});
            asked.push_back({kChoice, double(is.copy_len), there, most, at, policy});
        } else {
            const int matched = 4 + int(below(8)), tokens = int(below(9));
            in.insert(in.end(), {5, uint32_t(matched), uint32_t(tokens)});
            float all = 1;
            for (int j = 0; j < tokens; ++j) {
                all = std::min(all, ds41::adapt_blk::copy_survival(j + 1, matched, policy.km_survival(j + 1),
                                                                   policy.history_size()));
                asked.push_back({kChance, all, matched, j, 0, policy});
            }
        }
    }
    const std::string name = "/tmp/habits_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    size_t size = 0, at = 0;
    for (const Want& want : asked) size += want.kind == kMean ? 2 : 1;
    Words got(size + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = got.size() != size || status, choices = 0, copies = 0, others = 0, chances = 0;
    double mean_off = 0, chance_off = 0, rate_off = 0;
    for (const Want& want : asked) {
        if (at + (want.kind == kMean ? 2 : 1) > got.size()) break;
        double off = 0, limit = 0;
        if (want.kind == kMean) {
            const uint64_t is = got[at] + (uint64_t(got[at + 1]) << 32);
            at += 2;
            mean_off = std::max(mean_off, off = std::fabs(double(is) / kOne - want.value));
            limit = 2e-4;
        } else if (want.kind == kChance) {
            chance_off = std::max(chance_off, off = std::fabs(got[at++] / kOne - want.value));
            limit = 1e-6;
            ++chances;
        } else {
            const int is = int(got[at++]), was = int(want.value);
            ++choices;
            copies += was > 0;
            if (is != was) {
                ++others;
                off = is == 1 || is > std::min(want.there, std::max(2, want.most)) ? 1
                    : std::fabs(rate(want.policy, is, want.at) / rate(want.policy, was, want.at) - 1);
                rate_off = std::max(rate_off, off);
            }
            limit = 2e-6;
        }
        if (off > limit && wrong++ < 5)
            std::printf("kind %d (%d, %d, %d): the C++ has %g, off by %g\n", want.kind, want.there, want.most, want.at,
                        want.value, off);
    }
    std::printf("%zu requests; %zu means, off by %.1e at most; %zu lengths, %zu of them not 0, %zu different, by %.1e at "
                "most; %zu chances, off by %.1e at most; exit %d: %zu wrong\n", requests, learnt, mean_off, choices, copies,
                others, rate_off, chances, chance_off, status, wrong);
    return wrong != 0;
}
