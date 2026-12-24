// Compares `chances` with the C++ that it replaces, by way of the program `chances_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/chances_diff.cpp -o chances_diff && ./chances_diff COUNT SEED ./chances_run
//
// `accept_probability` is the C++ itself, in floats, and `exactly` is the same formula in doubles. Near 0 and 1 a float
// has few digits of `p / (1 - p)`, so the C++ is up to 3e-5 from the doubles there. So an answer from both numbers is
// wrong if it is more than 2e-6 from the doubles or 3e-5 from the C++, and one from a single number if it is 2e-9 off.
#include "ds41_profiled_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
uint32_t bits_of(float x) { uint32_t bits; std::memcpy(&bits, &x, 4); return bits; }
float of_bits(uint32_t bits) { float x; std::memcpy(&x, &bits, 4); return x; }

float number() {
    static const float odd[] = {0.0f, -0.0f, 1.0f, 1.5f, -1.0f, -1e-30f, 1e-4f, 1 - 1e-4f, 1e-30f, 1e-9f, 9.3132257e-10f,
                                INFINITY, -INFINITY, NAN, 0.5f, 0.49999997f, 0.99999994f, 1e-45f, 1e30f};
    switch (below(6)) {
        case 0: return odd[below(19)];
        case 1: return of_bits(uint32_t(rng()));
        case 2: return std::pow(10.0f, -6.0f * float(rng() >> 40) / float(1 << 24));
        case 3: return 1.0f - std::pow(10.0f, -6.0f * float(rng() >> 40) / float(1 << 24));
        default: return float(rng() >> 40) / float(1 << 24);
    }
}

double exactly(float pi, float conf, float temperature, bool first) {
    const bool cold = temperature <= 0, mild = temperature < 0.85f;
    const double bias = cold ? -0.409 : mild ? -0.606 : -0.256, a = cold ? 0.518 : mild ? 0.572 : 0.760;
    const double b = cold ? 0.544 : mild ? 0.458 : 0.416, own = cold ? 0.180 : mild ? -0.155 : -0.065;
    const auto lean = [](double p) { p = std::max(1e-4, std::min(p, 1 - 1e-4)); return std::log(p / (1 - p)); };
    return 1 / (1 + std::exp(-(bias + a * lean(pi) + b * lean(conf) + (first ? own : 0))));
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    static const float heats[] = {0.0f, 0.3f, 0.6f, 0.85f, 0.8499999f, 1.0f, 2.0f, -0.0f, NAN};
    for (size_t i = 0; i < count; ++i)
        in.insert(in.end(), {bits_of(number()), bits_of(number()), bits_of(heats[below(9)]), uint32_t(below(2))});
    const std::string name = "/tmp/chances_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(count + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = got.size() != count || status, both = 0;
    double most = 0, ours = 0, theirs = 0;
    for (size_t i = 0; i < count && i < got.size(); ++i) {
        const float pi = of_bits(in[4 * i]), conf = of_bits(in[4 * i + 1]), heat = of_bits(in[4 * i + 2]);
        const bool first = in[4 * i + 3];
        const double is = ds41::profiled_budget::accept_probability(pi, conf, heat, first ? 0 : 1);
        const double mine = got[i] / 1073741824.0;
        most = std::max(most, std::fabs(mine - is));
        bool off = std::fabs(mine - is) > 2e-9;
        if (std::isfinite(pi) && pi >= 0 && std::isfinite(conf) && conf >= 0) {
            ++both;
            const double here = std::fabs(mine - exactly(pi, conf, heat, first));
            ours = std::max(ours, here);
            theirs = std::max(theirs, std::fabs(is - exactly(pi, conf, heat, first)));
            off = here > 2e-6 || std::fabs(mine - is) > 3e-5;
        }
        if (off && wrong++ < 5)
            std::printf("question %zu: %g %g %g is %.9f, and not %.9f\n", i, pi, conf, heat, mine, is);
    }
    std::printf("%zu questions, %zu with both numbers: at most %.1e from the C++. From doubles we are %.1e and the C++ is "
                "%.1e; exit %d: %zu wrong\n", count, both, most, ours, theirs, status, wrong);
    return wrong != 0;
}
