// Compares `misses` with the C++ that it replaces, by way of the program `misses_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/misses_diff.cpp -o misses_diff && ./misses_diff COUNT SEED ./misses_run
//
// `WrongPathReuseState` and `apply_wpr_v2_multi_depth` are the C++ itself, with the defaults of the engine. What is
// kept after a pass is written here as in `12_step_tp4.cuh`. The C++ counts in doubles and `misses` in parts of 2^30,
// so a chance may be 2e-9 off. Where the second and the third token are as likely as each other, either may come first.
#include "ds41_hybrid_toprace.hpp"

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
using Miss = ds41::gumbel_top8::WrongPathReuseState;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
constexpr double kOne = 1073741824.0;

uint32_t chance() {
    static const uint32_t odd[] = {0, 1073741824, 1073741823, 1073740751, 1073740750, 1009317315, 1009317316, 966367642,
                                   515396076, 515396075, 450971566, 1};
    return below(8) ? uint32_t(below((1u << 30) + 1) >> below(6)) : odd[below(12)];
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    struct Want { int32_t token, second, third; double one, two, three; };
    std::vector<Want> wants;
    Miss miss;
    int place = 0;
    size_t passes = 0, raised = 0;
    for (size_t i = 0; i < count; ++i) {
        if (below(20) == 0) {
            miss.clear();
            in.push_back(0);
        } else {
            const int drafts = int(below(9)), accepted = int(below(drafts + 1)), at = int(below(1 << 20));
            in.insert(in.end(), {1, uint32_t(at), uint32_t(accepted), uint32_t(drafts + 1)});
            std::vector<int32_t> chosen;
            for (int j = 0; j <= drafts; ++j) in.push_back(uint32_t(chosen.emplace_back(int32_t(below(5)))));
            miss.clear();
            if (accepted < drafts)
                miss.record_multi(chosen.data() + accepted + 1, nullptr, std::min(4, drafts - accepted),
                                  at + accepted + 1, 7, 0.6f, 1.0f, 0);
            place = at + accepted + 1;
            ++passes;
        }
        const int guesses = int(below(9)), here = std::max(0, below(10) ? place : place + int(below(9)) - 4);
        const bool drawn = below(4), thirds = below(3);
        int32_t token[8], second[8], third[8];
        double one[8], two[8], three[8];
        in.insert(in.end(), {2, uint32_t(here), drawn, uint32_t(guesses)});
        for (int j = 0; j < guesses; ++j) {
            token[j] = int32_t(below(5));
            second[j] = below(8) ? int32_t(below(5)) : -1;
            third[j] = thirds && below(8) ? int32_t(below(5)) : -1;
            const uint32_t a = chance(), b = below(2) ? chance() : uint32_t(below((1u << 30) - a + 1));
            const uint32_t c = !thirds ? 0 : below(20) == 0 ? b : below(2) ? chance() >> 1 : 0;
            one[j] = a / kOne, two[j] = b / kOne, three[j] = c / kOne;
            in.insert(in.end(), {uint32_t(token[j]), uint32_t(second[j]), uint32_t(third[j]), a, b, c});
        }
        raised += size_t(ds41::p23b::apply_wpr_v2_multi_depth(
            miss, here, guesses, 7, 0.6f, 1.0f, 0, token, second, thirds ? third : nullptr, one, two,
            thirds ? three : nullptr, drawn, thirds, true));
        for (int j = 0; j < guesses; ++j) wants.push_back({token[j], second[j], third[j], one[j], two[j], three[j]});
    }
    const std::string name = "/tmp/misses_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(6 * wants.size() + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = got.size() != 6 * wants.size() || status, turned = 0;
    double most = 0;
    for (size_t i = 0; i < wants.size() && 6 * i + 5 < got.size(); ++i) {
        const Want& is = wants[i];
        const uint32_t* mine = got.data() + 6 * i;
        const double off = std::max({std::fabs(mine[3] / kOne - is.one), std::fabs(mine[4] / kOne - is.two),
                                     std::fabs(mine[5] / kOne - is.three)});
        most = std::max(most, off);
        const bool same = int32_t(mine[1]) == is.second && int32_t(mine[2]) == is.third;
        const bool other = int32_t(mine[1]) == is.third && int32_t(mine[2]) == is.second
            && std::fabs(is.two - is.three) < 4e-9;
        turned += !same && other;
        if ((int32_t(mine[0]) != is.token || !(same || other) || off > 2e-9) && wrong++ < 5)
            std::printf("guess %zu: %d %d %d %.10f %.10f %.10f, and not %d %d %d %.10f %.10f %.10f\n", i, int(mine[0]),
                        int(mine[1]), int(mine[2]), mine[3] / kOne, mine[4] / kOne, mine[5] / kOne, is.token, is.second,
                        is.third, is.one, is.two, is.three);
    }
    std::printf("%zu passes, %zu guesses, %zu of them raised, %zu in another order; at most %.1e off; exit %d: %zu "
                "wrong\n", passes, wants.size(), raised, turned, most, status, wrong);
    return wrong != 0;
}
