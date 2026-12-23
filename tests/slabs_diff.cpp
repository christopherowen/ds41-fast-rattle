// Compares `slabs`, and what `pool` says of the memory of pages, with `ElasticKvVmm` of include/ds41_kv_vmm.hpp.
//
//   bazel build //tests/slabs_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include tests/slabs_diff.cpp -o slabs_diff
//   ./slabs_diff 2000 1 bazel-bin/tests/slabs_run/slabs_run
//
// Each round has a pool and requests that come and go. They take pages and give them back, as many as they like. Before
// one gets its pages, slabs get memory as in `ensure_kv_vmm_pages_lockstep_locked`, and between two of them slabs lose it
// as in `kv_vmm_shrink_tick_locked` (both in src/engine/10_step_common.cuh). The memory of the ranks comes and goes, so
// a `Map` is often refused. The C++ gets no reserve for forks, and no pages that a request may still come to need: the
// port gives a request all of its pages at once.
//
// After a refusal the C++ evicts slots, and asks for the same slabs again each time. `slabs` asks again only if fewer are
// needed or a rank has more memory. So where it asks for nothing, what the C++ asks for has to be refused too.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds41_kv_vmm.hpp"

namespace vmm = ds41::kv_vmm;
using List = std::vector<int32_t>;

// It has memory whenever it is asked, because `slabs_diff` decides that itself.
struct Backend final : vmm::VmmBackend {
    vmm::GranuleOpResult map_granule(int, size_t, size_t) override { return vmm::GranuleOpResult::kOk; }
    bool zero_granule(int, size_t, size_t) override { return true; }
    bool sync_stream() override { return true; }
    bool unmap_granule(int, size_t, size_t) override { return true; }
};

struct Expected {
    uint64_t round;
    const char *what;
    List answer;
};

static std::vector<uint32_t> questions;
static std::vector<Expected> expected;
static uint64_t counts[8];

static void ask(uint64_t round, const char *what, const std::vector<uint32_t> &words, const List &answer) {
    questions.insert(questions.end(), words.begin(), words.end());
    expected.push_back({round, what, answer});
}

static void play(uint64_t round, std::mt19937_64 &rng) {
    auto within = [&](uint64_t low, uint64_t high) { return (uint32_t)(low + rng() % (high - low + 1)); };
    auto once_in = [&](uint32_t count) { return rng() % count == 0; };
    Backend backend;
    vmm::ElasticKvVmm pool;
    vmm::Config config;
    config.enabled = true;
    const uint32_t size = once_in(4) ? 1 : within(1, 40), pages = within(1, size * within(1, 60));
    if (once_in(2)) {
        config.init_slabs = within(1, 8);
        config.min_slabs = within(0, 8);
        config.headroom_slabs = within(0, 5);
        config.shrink_hysteresis_slabs = within(0, 6);
        config.shrink_cooldown_ms = within(0, 3000);
    }
    const uint32_t floor = once_in(3) ? 0 : within(1, 6000), cost = within(1, 1500);
    const size_t bytes = 4096;
    if (!pool.init(pages, size, 65536, 1, &bytes)) { fprintf(stderr, "no pool\n"); exit(2); }
    List slabs;
    pool.select_slabs_to_map(1, config.init_slabs - 1, slabs);
    ask(round, "the first slabs", {0, pages, size, (uint32_t)config.init_slabs, (uint32_t)config.min_slabs,
        (uint32_t)config.headroom_slabs, (uint32_t)config.shrink_hysteresis_slabs,
        (uint32_t)config.shrink_cooldown_ms, floor + (uint32_t)config.pressure_margin_mib}, slabs);

    uint32_t now = within(0, 5000), least = floor + cost * within(0, 60);
    uint64_t grown = 0;
    bool has_grown = false;
    auto map = [&](const List &chosen) {
        if (pool.map_slabs(chosen, backend) != vmm::MapResult::kOk) { fprintf(stderr, "not mapped\n"); exit(2); }
        for (int32_t slab : chosen) ask(round, "a new slab", {2, (uint32_t)slab}, {1});
        if (once_in(4)) ask(round, "a slab that has memory", {2, (uint32_t)chosen[0]}, {0});
        least -= std::min<uint64_t>(least, (uint64_t)chosen.size() * cost);
        grown = now;
        has_grown = true;
        ask(round, "the time", {3, now}, {});
    };
    map(slabs);

    std::vector<List> held;
    size_t refused = 0;  // how many slabs were refused last, and how much memory there was
    uint32_t had = 0;
    auto fits = [&](const List &chosen) { return (uint64_t)chosen.size() * cost + floor <= least; };
    // Slabs that some rank has no memory for: `slabs` hears of it if it would ask for them too.
    auto grow = [&](uint32_t need) {
        while (pool.free_pages() < (int)need) {
            const uint32_t lacks = need - pool.free_pages();
            List all, few;
            pool.select_slabs_to_map(need, config.headroom_slabs, all);
            pool.select_slabs_to_map(need, 0, few);
            if (all.empty()) { ask(round, "nothing is left", {1, lacks, least}, {}); return false; }
            auto allows = [&](const List &chosen) { return refused == 0 || chosen.size() < refused || had < least; };
            bool done = false;
            for (const List *chosen : {&all, &few}) {
                if (!allows(*chosen)) {
                    ++counts[4];
                    if (fits(*chosen)) {
                        printf("round %llu: %zu slabs aren't asked for, and there is memory\n",
                            (unsigned long long)round, chosen->size());
                        exit(1);
                    }
                    continue;
                }
                ask(round, "slabs for a request", {1, lacks, least}, *chosen);
                ++counts[0];
                if (fits(*chosen)) { map(*chosen); done = true; break; }
                ++counts[1];
                refused = chosen->size();
                had = least;
                ask(round, "a refusal", {4, (uint32_t)refused, least}, {});
            }
            if (done) continue;
            ask(round, "nothing after a refusal", {1, lacks, least}, {});
            return false;
        }
        ask(round, "enough", {1, 0, least}, {});
        return true;
    };

    const uint32_t steps = within(5, 80);
    for (uint32_t step = 0; step < steps; ++step) {
        now += once_in(3) ? within(0, 3000) : within(0, 300);
        if (once_in(5)) least = floor + within(0, once_in(2) ? 1500 : 60 * cost);
        const uint32_t what = within(0, 5);
        if (what < 3) {
            const uint32_t need = within(1, once_in(3) ? pages : std::max(1u, pages / 6));
            bool has = grow(need);
            // Parked slots go until there is room.
            while (!has && !held.empty()) {
                for (int32_t page : held.front()) pool.free_page(page);
                held.erase(held.begin());
                has = grow(need);
            }
            if (!has) { ++counts[2]; continue; }
            held.emplace_back();
            for (uint32_t left = need; left > 0; --left) held.back().push_back(pool.alloc_page());
        } else if (what < 5 && !held.empty()) {
            const size_t which = rng() % held.size();
            for (int32_t page : held[which]) pool.free_page(page);
            held.erase(held.begin() + which);
        }
        const bool idle = once_in(2), short_of = least < floor + config.pressure_margin_mib;
        List lose;
        pool.plan_shrink_slabs(config, short_of, idle,
            has_grown ? now - grown : (uint64_t)config.shrink_cooldown_ms, lose);
        std::vector<uint32_t> question{5, idle, least, now};
        for (int slab = 0; slab < pool.num_slabs(); ++slab) question.push_back(pool.slab_live_pages(slab) > 0);
        List sorted = lose;
        std::sort(sorted.begin(), sorted.end());
        ask(round, "slabs that nobody needs", question, sorted);
        ++counts[5];
        if (lose.empty() || once_in(5)) continue;
        ++counts[3];
        if (short_of) ++counts[6];
        if (!pool.unmap_slabs(lose, backend)) { fprintf(stderr, "not unmapped\n"); exit(2); }
        for (int32_t slab : lose) ask(round, "a slab loses its memory", {6, (uint32_t)slab}, {1});
        if (once_in(4)) ask(round, "a slab without memory", {6, (uint32_t)lose[0]}, {0});
        ask(round, "slabs are gone", {7}, {});
        least += lose.size() * cost;
        refused = 0;
    }
    for (const List &pages_of : held) for (int32_t page : pages_of) pool.free_page(page);
}

static std::vector<uint32_t> read(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::vector<uint32_t> words(file ? (size_t)file.tellg() / 4 : 0);
    file.seekg(0);
    file.read((char *)words.data(), words.size() * 4);
    return words;
}

int main(int count, char **words) {
    if (count != 4) { fprintf(stderr, "slabs_diff ROUNDS SEED PROGRAM\n"); return 2; }
    std::mt19937_64 rng(strtoull(words[2], nullptr, 10));
    const uint64_t rounds = strtoull(words[1], nullptr, 10);
    for (uint64_t round = 0; round < rounds; ++round) play(round, rng);
    const std::string path = "/tmp/slabs_diff." + std::to_string(rng());
    std::ofstream(path + ".in", std::ios::binary).write((const char *)questions.data(), questions.size() * 4);
    const std::string command = std::string(words[3]) + " < " + path + ".in > " + path + ".out";
    if (system(command.c_str()) != 0) { fprintf(stderr, "the program failed\n"); return 2; }
    const std::vector<uint32_t> answers = read(path + ".out");
    remove((path + ".in").c_str());
    remove((path + ".out").c_str());
    size_t at = 0;
    int wrong = 0;
    for (const Expected &one : expected) {
        const size_t size = at < answers.size() ? answers[at++] : 0;
        List answer;
        for (size_t left = size; left > 0 && at < answers.size(); --left) answer.push_back(answers[at++]);
        if (answer == one.answer) continue;
        if (++wrong > 10) continue;
        printf("round %llu, %s:", (unsigned long long)one.round, one.what);
        for (int32_t slab : answer) printf(" %d", slab);
        printf(", and the C++ has");
        for (int32_t slab : one.answer) printf(" %d", slab);
        printf("\n");
    }
    if (at != answers.size()) { printf("%zu numbers too many\n", answers.size() - at); ++wrong; }
    printf("%llu rounds, %zu questions: %llu times slabs for a request, %llu of them refused, %llu requests without "
           "memory; %llu times slabs that nobody needs, %llu times there are some, %llu of them for want of memory; "
           "%llu times nothing is asked for, and the C++ would be refused. %d differences\n",
        (unsigned long long)rounds, expected.size(), (unsigned long long)counts[0], (unsigned long long)counts[1],
        (unsigned long long)counts[2], (unsigned long long)counts[5], (unsigned long long)counts[3],
        (unsigned long long)counts[6], (unsigned long long)counts[4], wrong);
    return wrong > 0;
}
