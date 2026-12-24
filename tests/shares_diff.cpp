// Compares `shares` with the C++ that it replaces, by way of the program `shares_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/shares_diff.cpp -o shares_diff && ./shares_diff COUNT SEED ./shares_run
//
// `profiled_budget::plan` is the C++ itself. It counts in floats, and `shares` in whole numbers. So where two shares are as
// good as each other, the two may choose differently: that is counted, and it is wrong if either is worse by 2e-6.
#include "ds41_profiled_budget.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using ds41::profiled_budget::CostTable;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
float some() { return float(rng() >> 40) / float(1 << 24); }

struct Asked { std::vector<std::vector<float>> chances; CostTable cost; int drafting; float context; Words is; };

// Tokens for the time, as exactly as doubles have it.
double rate(const Asked& a, const uint32_t* drafts) {
    const int slots = int(a.chances.size());
    double tokens = slots;
    int rows = slots;
    for (int i = 0; i < slots; ++i) {
        double lowest = 1;
        for (uint32_t j = 0; j < drafts[i]; ++j) {
            const float p = a.chances[i][j];
            tokens += lowest = std::isfinite(p) ? std::max(0.0, std::min<double>(p, lowest)) : 0.0;
        }
        rows += drafts[i];
    }
    return tokens / a.cost.step_ms(rows, slots, a.drafting, a.context);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    std::vector<Asked> asked;
    size_t slots_seen = 0, drafts_seen = 0, limited = 0;
    for (size_t i = 0; i < count; ++i) {
        Asked a;
        const int slots = below(4) ? 2 + int(below(15)) : 1 + int(below(64));
        const int deepest = below(3) ? 5 : 1 + int(below(8)), manner = int(below(8));
        const float good = 0.3f + 0.7f * some();
        int neural = 0;
        a.drafting = 0;
        std::vector<uint32_t> chances;
        double context = 0;
        for (int slot = 0; slot < slots; ++slot) {
            std::vector<float> own;
            const int depth = below(12) ? deepest : int(below(deepest + 1));
            float all = 1.0f;
            for (int j = 0; j < depth; ++j) {
                float p = manner == 0 ? 0.25f * float(below(5)) : 1 - (1 - good) * 2 * some() * some();
                if (manner == 1 && below(30) == 0) p = 0;
                all *= p;
                own.push_back(manner == 2 ? some() * 1.2f : manner == 3 && below(9) == 0 ? NAN
                    : manner == 4 ? 0.5f : all);
            }
            for (int j = 0; j < 8; ++j) {
                const float p = j < depth ? own[j] : 0.0f;
                chances.push_back(std::isfinite(p) && p > 0 ? uint32_t(std::min(1.0f, p) * 1073741824.0f) : 0);
            }
            a.drafting += depth > 0;
            neural += depth > 0 && below(5);
            context += double(below(3) ? below(9000) : below(200000));
            a.chances.push_back(std::move(own));
        }
        const int block = below(2) ? 5 : 3 + 4 * int(below(2));
        if (a.drafting)
            a.cost.overhead_per_draft_ms *= float(neural) / float(a.drafting) * float(block) / 5.0f;
        a.context = float(context / slots);
        const uint32_t mean = uint32_t(std::min(8192.0, context / slots));
        const int rows = below(3) ? 192 : int(below(200));
        const uint32_t turn = below(2) ? uint32_t(below(1000)) : uint32_t(rng());
        const uint32_t fixed = 340000 + 10000 * uint32_t(block * neural) + 27 * mean;
        in.insert(in.end(), {uint32_t(rows), fixed, turn, uint32_t(chances.size())});
        in.insert(in.end(), chances.begin(), chances.end());
        const auto is = ds41::profiled_budget::plan(a.chances, 8, rows, a.context, turn, a.cost);
        a.is.assign(is.drafts.begin(), is.drafts.end());
        for (uint32_t drafts : a.is) drafts_seen += drafts;
        slots_seen += slots;
        limited += is.rows == rows;
        asked.push_back(std::move(a));
    }
    const std::string name = "/tmp/shares_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(slots_seen + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = got.size() != slots_seen || status, others = 0, moved = 0, at = 0;
    double most = 0;
    for (size_t i = 0; i < count && at + asked[i].is.size() <= got.size(); at += asked[i++].is.size()) {
        const Asked& a = asked[i];
        if (std::equal(a.is.begin(), a.is.end(), got.begin() + at)) continue;
        ++others;
        bool legal = true;
        for (size_t j = 0; j < a.is.size(); ++j) {
            legal = legal && got[at + j] <= a.chances[j].size();
            moved += got[at + j] != a.is[j];
        }
        const double off = legal ? std::fabs(rate(a, &got[at]) / rate(a, a.is.data()) - 1) : 1;
        most = std::max(most, off);
        if (off > 2e-6 && wrong++ < 5)
            std::printf("pass %zu with %zu slots: the rates differ by %g\n", i, a.is.size(), off);
    }
    std::printf("%zu passes, %zu slots, %zu drafts, %zu passes at their limit; %zu with other shares, in %zu slots, "
                "where the tokens per time differ by %.1e at most; "
                "exit %d: %zu wrong\n", count, slots_seen, drafts_seen, limited, others, moved, most, status, wrong);
    return wrong != 0;
}
