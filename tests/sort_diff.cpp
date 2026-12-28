// Compares `mover_kinds::sorter` with the C++ that it replaces, by way of the program `sort_table`. DS41 is a checkout
// of ds41-fast at the commit in upstreams.json.
//   (cd mover-kinds && cargo build --release)
//   g++ -std=c++20 -O2 -I$DS41/include tests/sort_diff.cpp -o sort_diff
//   ./sort_diff COUNT SEED mover-kinds/target/release/sort_table
//
// `PageSorter` is the C++ itself. It reads memory that is made up here: pages of two kinds, of one, or without any
// difference, with noise, drift, sets that leak into the next ones, stretches where much is disturbed, and launches
// that fail. All that it was told goes to the other program, which has to ask for the same sets in the same order, and
// to end with the same kinds and the same report, all to the last bit.
#include "ds41_page_sort.hpp"

#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>

namespace {
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
double part() { return double(rng() >> 11) * 0x1p-53; }
double bell() { static std::normal_distribution<double> bell; return bell(rng); }
void put(Words& out, uint64_t value) { out.push_back(uint32_t(value)); out.push_back(uint32_t(value >> 32)); }
void put(Words& out, double value) { uint64_t bits; std::memcpy(&bits, &value, 8); put(out, bits); }
uint32_t bits_of(float value) { uint32_t bits; std::memcpy(&bits, &value, 4); return bits; }

struct Memory {
    std::vector<uint8_t> kind;
    std::vector<float> own; // some pages are a little slower than others
    double noise, gap, drift, tail, speed, disturbed, late = 0.0, now = 0.0;
    int fails_at = -1, launches = 0;
    double of_sets = 0.0;   // the gap for sets of more than two pages
    double equal = 0.0;     // so many of those are read as fast as if they had one kind
    bool odd = false;       // answers that no memory would give
    Words* in; Words* out;

    double elapsed() {
        in->push_back(1); put(*in, now);
        const double was = now;
        now += late; // looking at the clock takes time too
        return was;
    }
    bool operator()(const uint32_t* pages, int tests, int per_test, float* us) {
        out->push_back(per_test); out->push_back(tests);
        out->insert(out->end(), pages, pages + size_t(tests) * per_test);
        in->push_back(2);
        if (launches++ == fails_at) { in->push_back(0); return false; }
        in->push_back(tests);
        std::vector<double> slower(size_t(tests) + 2, 0.0);
        const double one = 8.15 * per_test * speed;
        for (int t = 0; t < tests; ++t) {
            double ones = 0.0, extra = 0.0;
            for (int k = 0; k < per_test; ++k) { const uint32_t page = pages[size_t(t) * per_test + k]; ones += kind.at(page); extra += own[page]; }
            const double q = std::fabs(2.0 * ones / per_test - 1.0);
            const double most = per_test == 2 ? gap : equal > 0.0 && part() < equal ? 0.0 : of_sets;
            slower[size_t(t) + 1] = one * most * (1.0 - q * q * q);
            const bool is_bad = part() < (t % 1500 < 128 ? disturbed : 0.001);
            us[t] = float(one + (per_test == 2 ? extra : 0.0) + noise * bell() * std::sqrt(per_test / 2.0) + (per_test == 2 && part() < tail ? 1.1 * part() : 0.0)
                          + drift * std::sin(now / 300.0) * per_test / 2.0 + (is_bad ? 30.0 * part() : 0.0));
            if (odd && below(50) == 0) us[t] = below(2) ? 0.0f : 1e20f;
            now += (one + slower[size_t(t) + 1]) * 1e-3;
        }
        for (int t = 0; t < tests; ++t) {
            const double* s = &slower[size_t(t)];
            us[t] += float(per_test == 2 ? 0.22 * s[0] + 0.66 * s[1] + 0.12 * s[2] : s[1]);
            in->push_back(bits_of(us[t]));
        }
        return true;
    }
};

size_t sorted = 0, one_kind = 0, refused = 0, launches = 0;

void sort(Words& in, Words& out) {
    Memory memory;
    memory.in = &in; memory.out = &out;
    const bool has_few = below(6) == 0; // of one kind: about as many as the last check needs
    const size_t n = below(20) == 0 ? below(1100) : has_few || below(3) ? 1024 + below(3000) : 1024 + below(20000);
    memory.kind.resize(n); memory.own.resize(n);
    const double share = has_few ? (20.0 + double(below(120))) / double(n + 1) : below(4) ? 0.3 + 0.4 * part() : part();
    const double keep = has_few || below(2) ? 0.0 : part(), offset = below(2) ? 0.05 : 0.15 * part();
    const size_t stretch = !has_few && below(4) == 0 ? 1 + below(n + 1) : 0; // memory that comes sorted already
    for (size_t i = 0; i < n; ++i) {
        memory.kind[i] = stretch ? (i / stretch) & 1 : i && part() < keep ? memory.kind[i - 1] : part() < share;
        memory.own[i] = float(offset * bell());
    }
    memory.noise = below(4) ? 0.16 : part();
    memory.gap = below(6) == 0 ? 0.0 : below(3) ? 0.086 : 0.12 * part();
    memory.of_sets = memory.gap;
    // Near the limits of the last check: 3 % in the median, and 10 of 12 rounds.
    if (below(4) == 0) { memory.of_sets = 0.02 + 0.04 * part(); memory.equal = 0.3 * part(); }
    memory.drift = below(2) ? 0.3 : 2.0 * part();
    memory.tail = below(3) ? 0.08 : 0.5 * part();
    memory.speed = below(3) ? 1.0 : 0.9 + 0.2 * part();
    memory.disturbed = below(3) ? 0.25 : part();
    if (below(8) == 0) memory.fails_at = below(12);
    if (below(8) == 0) memory.late = 200.0 * part();
    memory.odd = below(20) == 0;
    const double limit = below(3) ? 6000.0 : below(3) ? 700.0 * part() : 100.0 * part();
    const uint64_t seed = below(4) ? rng() : below(3);
    in.push_back(0); in.push_back(n); put(in, limit); put(in, seed);
    auto elapsed = [&memory] { return memory.elapsed(); };
    std::vector<uint8_t> kinds(n, 9);
    ds41::page_sort::Report r;
    ds41::page_sort::PageSorter<Memory, decltype(elapsed)> sorter(memory, elapsed, n, limit, nullptr, seed);
    const bool ok = sorter.run(kinds.data(), r);
    in.push_back(3);
    sorted += ok && !r.one_kind; one_kind += r.one_kind; refused += !ok; launches += memory.launches;
    out.push_back(0); out.push_back(ok);
    if (ok) out.insert(out.end(), kinds.begin(), kinds.end());
    for (const int count : r.pages) out.push_back(count);
    for (const double x : {r.humps, r.us[0], r.us[1], r.gbps[0], r.gbps[1], r.gbps[2], r.wrong, r.ms}) put(out, x);
    out.insert(out.end(), {uint32_t(r.tests), uint32_t(r.again), uint32_t(r.one_kind)});
    char line[512];
    const int length = ds41::page_sort::print_line(line, sizeof line, r, ok);
    out.push_back(length);
    for (int i = 0; i < length; ++i) out.push_back(uint8_t(line[i]));
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    size_t wrong = 0;
    for (size_t i = 0; i < count; ++i) {
        Words in, wanted;
        sort(in, wanted);
        const std::string name = "/tmp/sort_diff." + std::to_string(getpid());
        FILE* file = std::fopen(name.c_str(), "wb");
        if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
        FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
        if (!program) return 2;
        Words got(wanted.size() + 1);
        got.resize(std::fread(got.data(), 4, got.size(), program));
        const int status = pclose(program);
        std::remove(name.c_str());
        if (got == wanted && status == 0) continue;
        size_t at = 0;
        while (at < got.size() && at < wanted.size() && got[at] == wanted[at]) ++at;
        if (wrong++ < 5) std::printf("memory %zu: word %zu of %zu differs, exit %d\n", i, at, wanted.size(), status);
    }
    std::printf("%zu memories: %zu sorted, %zu of one kind, %zu without an answer, %zu launches: %zu wrong\n", count, sorted, one_kind, refused, launches, wrong);
    return wrong != 0;
}
