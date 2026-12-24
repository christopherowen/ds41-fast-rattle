// Compares `slabs` with the choices of include/ds41_kv_vmm.hpp.
//
//   bazel build //tests/slabs_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include tests/slabs_diff.cpp -o slabs_diff
//   ./slabs_diff 20000 1 bazel-bin/tests/slabs_run/slabs_run
//
// Each round makes a pool with some mapped slabs, some of which have live pages. Then the same questions go to both:
// which slabs a request needs, with and without the ones to spare, after nothing, or after a refusal; and which slabs may
// go, with and without pressure, soon after the pool grew and later.
//
// Then slots take pages and give them back, while slabs get memory and lose it in `pool`. A small model here knows which
// slabs have some, and checks each step: every page in a table has memory, only slabs without a page in use are taken,
// and the counts of free pages are right.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds41_kv_vmm.hpp"

namespace vm = ds41::kv_vmm;
using Words = std::vector<uint32_t>;

struct Backend : vm::VmmBackend {
    vm::GranuleOpResult map_granule(int, size_t, size_t) override { return vm::GranuleOpResult::kOk; }
    bool zero_granule(int, size_t, size_t) override { return true; }
    bool sync_stream() override { return true; }
    bool unmap_granule(int, size_t, size_t) override { return true; }
};

static void check(bool is, const char* what, size_t at) {
    if (is) return;
    std::printf("[FAIL] %s, question %zu\n", what, at);
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "slabs_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    std::mt19937_64 random(std::strtoull(argv[2], nullptr, 10));
    auto below = [&](uint64_t n) { return static_cast<uint32_t>(random() % n); };

    Words asked;
    std::vector<Words> wanted;
    long grows = 0, bare = 0, none = 0, too_few = 0, shrinks = 0, stays = 0, pressed = 0, most = 0;
    for (long round = 0; round < rounds; ++round) {
        const uint32_t size = below(3) ? 1 + below(12) : 64 * (1 + below(4));
        const uint32_t pages = 1 + below(size * (1 + below(below(20) ? 24 : 200)));
        const uint32_t count = 1 + (pages - 1) / size;
        vm::ElasticKvVmm pool;
        const size_t bytes[1] = {4096};
        check(pool.init(int(pages), int(size), 4096, 1, bytes), "the pool should be made", asked.size());
        Backend backend;
        std::vector<int32_t> mapped;
        const uint32_t rate = below(5);
        for (uint32_t slab = 0; slab < count; ++slab) if (below(4) < rate) mapped.push_back(int32_t(slab));
        check(pool.map_slabs(mapped, backend) == vm::MapResult::kOk, "the slabs should be mapped", asked.size());

        // All pages are taken, and then given back, but for some of the slabs that stay in use.
        std::vector<int32_t> taken;
        for (int32_t page; (page = pool.alloc_page()) >= 0;) taken.push_back(page);
        std::vector<uint32_t> flags(count, 0);
        const uint32_t busy = below(5);
        for (int32_t slab : mapped) flags[slab] = 1 + (below(4) < busy ? 2 : 0);
        std::vector<char> holds(count, 0);
        for (int32_t page : taken) {
            const uint32_t slab = uint32_t(page) / size;
            const bool last = uint32_t(page) == std::min(pages, (slab + 1) * size) - 1;
            if ((flags[slab] & 2) && (below(3) == 0 || (last && !holds[slab]))) holds[slab] = 1;
            else check(pool.free_page(page), "the page should be free again", asked.size());
        }

        vm::Config config{};
        config.enabled = true;
        config.slab_pages = int(size);
        config.init_slabs = int(below(6));
        config.min_slabs = int(below(2) ? 4 : below(10));
        config.headroom_slabs = int(below(2) ? 2 : below(6));
        config.shrink_hysteresis_slabs = int(below(2) ? 4 : below(8));
        config.shrink_cooldown_ms = int(below(3000));
        const uint32_t floor = below(4000), margin = 1024, free_mib = below(6000);
        const uint32_t now = 10000 + below(5000), since = below(4000);
        const bool idle = below(2), grew = below(3);

        auto ask = [&](uint32_t kind, uint32_t lacks, uint32_t refused, uint32_t before, std::vector<int32_t> answer) {
            Words question{kind, size, pages, uint32_t(config.init_slabs), uint32_t(config.min_slabs), uint32_t(config.headroom_slabs),
                uint32_t(config.shrink_hysteresis_slabs), uint32_t(config.shrink_cooldown_ms), floor + margin, lacks, free_mib,
                idle, now, grew ? now - since + 1 : 0, refused, before};
            question.insert(question.end(), flags.begin(), flags.end());
            asked.push_back(uint32_t(question.size()));
            asked.insert(asked.end(), question.begin(), question.end());
            std::sort(answer.begin(), answer.end());
            most = std::max(most, long(answer.size()));
            wanted.emplace_back(answer.begin(), answer.end());
        };

        // What a request needs. The C++ is told how many pages have to be free.
        const uint32_t lacks = below(8) ? 1 + below(below(2) ? 2 * size : pages + 5) : 0;
        const int need = pool.free_pages() + int(lacks);
        std::vector<int32_t> with_more, only;
        pool.select_slabs_to_map(lacks ? need : 0, config.headroom_slabs, with_more);
        pool.select_slabs_to_map(lacks ? need : 0, 0, only);
        ask(1, lacks, 0, 0, with_more);
        grows += !with_more.empty();
        too_few += lacks > 0 && only.size() + mapped.size() == count;
        // The first try was refused, so the next is for fewer slabs, unless that is the same. Then there is none, as the
        // C++ gives up. It asks again only if some rank has more memory.
        if (!with_more.empty()) {
            ask(1, lacks, uint32_t(with_more.size()), free_mib, only.size() < with_more.size() ? only : std::vector<int32_t>{});
            bare += only.size() < with_more.size();
            ask(1, lacks, uint32_t(only.size()), free_mib + below(3), {});
            ++none;
            if (free_mib > 0) ask(1, lacks, uint32_t(only.size()), free_mib - 1, with_more);
        }

        // What may go.
        std::vector<int32_t> go;
        const bool press = free_mib < floor + margin;
        pool.plan_shrink_slabs(config, press, idle, grew ? since : uint32_t(config.shrink_cooldown_ms), go);
        ask(2, 0, 0, 0, go);
        go.empty() ? ++stays : ++shrinks;
        pressed += press && !go.empty();
        if (!go.empty()) check(pool.unmap_slabs(go, backend), "the C++ should take them", asked.size());

        // The slabs at the start, as `init_pool` in src/runtime/21_kv_pool.cuh has them.
        if (mapped.empty()) {
            std::vector<int32_t> first;
            for (int slab = 0; slab < std::max(1, std::min(config.init_slabs, int(count))); ++slab) first.push_back(slab);
            ask(0, 0, 0, 0, first);
        }
    }

    // The steps of each pool, and the place of its question.
    struct Pool { uint32_t size, pages, slots; Words steps; };
    std::vector<Pool> pools;
    for (long round = 0; round < rounds / 10 + 1; ++round) {
        Pool pool{1 + below(20), 1 + below(300), 1 + below(5), {}};
        const uint32_t count = 1 + (pool.pages - 1) / pool.size;
        for (uint32_t step = 0; step < 60; ++step) {
            const uint32_t kind = below(4);
            const uint32_t what = kind < 2 ? below(count + (below(20) == 0 ? 3 : 0)) : below(pool.slots);
            const uint32_t tokens = kind == 2 ? below(below(2) ? 400 : 3000) : kind == 1 ? 1 + below(below(2) ? 2 : count + 2) : 0;
            pool.steps.insert(pool.steps.end(), {kind, what, tokens});
        }
        asked.insert(asked.end(), {uint32_t(4 + pool.steps.size()), 3, pool.size, pool.pages, pool.slots});
        asked.insert(asked.end(), pool.steps.begin(), pool.steps.end());
        pools.push_back(pool);
    }

    const std::string stem = "slabs_diff." + std::string(argv[2]);
    std::ofstream(stem + ".in", std::ios::binary)
        .write(reinterpret_cast<const char*>(asked.data()), std::streamsize(asked.size() * 4));
    if (std::system((std::string(argv[3]) + " < " + stem + ".in > " + stem + ".out").c_str()) != 0) {
        std::fprintf(stderr, "the program failed\n");
        return 1;
    }
    std::ifstream file(stem + ".out", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(file)), {});
    Words got(bytes.size() / 4);
    std::copy(bytes.begin(), bytes.begin() + long(got.size() * 4), reinterpret_cast<char*>(got.data()));
    size_t at = 0;
    for (size_t question = 0; question < wanted.size(); ++question) {
        check(at < got.size() && got[at] == wanted[question].size(), "another number of slabs", question);
        check(at + 1 + got[at] <= got.size(), "the answer should be whole", question);
        check(std::equal(wanted[question].begin(), wanted[question].end(), got.begin() + long(at) + 1), "other slabs", question);
        at += 1 + got[at];
    }
    long added = 0, taken_away = 0, together = 0, in_use = 0, given = 0, no_room = 0;
    for (const Pool& pool : pools) {
        check(at < got.size() && at + 1 + got[at] <= got.size(), "the answer should be whole", at);
        const size_t end = at + 1 + got[at];
        ++at;
        std::vector<char> mapped(1 + (pool.pages - 1) / pool.size, 0);
        Words before;
        for (size_t step = 0; step < pool.steps.size(); step += 3) {
            const uint32_t kind = pool.steps[step], slab = pool.steps[step + 1];
            check(at + 5 <= end && at + 5 + got[at + 4] <= end, "the step should be there", at);
            const uint32_t did = got[at];
            const bool used = got[at + 3];
            const uint32_t free = got[at + 1], with_memory = got[at + 2];
            const Words held(got.begin() + long(at) + 5, got.begin() + long(at) + 5 + got[at + 4]);
            at += 5 + held.size();
            const auto in_slab = [&](uint32_t page) { return page / pool.size == slab; };
            if (kind < 2) {
                const bool now_used = std::any_of(before.begin(), before.end(), in_slab);
                check(held == before, "a table has changed", at);
                check(used == now_used, "whether the slab is in use", at);
                // One slab gets memory. Of those that shall lose it, each goes that has some and isn't in use.
                uint32_t can = 0;
                for (size_t one = slab; one < std::min(mapped.size(), size_t(slab) + (kind == 0 ? 1 : pool.steps[step + 2])); ++one) {
                    const auto in_this = [&](uint32_t page) { return page / pool.size == one; };
                    if (kind == 0 ? mapped[one] : !mapped[one] || std::any_of(before.begin(), before.end(), in_this)) continue;
                    mapped[one] = kind == 0;
                    ++can;
                }
                check(did == can, "how many slabs can do it", at);
                kind == 0 ? added += did : taken_away += did;
                together += kind == 1 && did > 1;
                in_use += kind == 1 && now_used;
            } else {
                kind == 2 && !did ? ++no_room : ++given;
            }
            uint32_t all = 0;
            for (uint32_t page = 0; page < pool.pages; ++page) all += mapped[page / pool.size];
            check(with_memory == all, "how many pages have memory", at);
            // Nothing is shared here, so each page is in one place.
            Words sorted = held;
            std::sort(sorted.begin(), sorted.end());
            check(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "a page is there twice", at);
            check(free + held.size() == all, "how many pages are free", at);
            for (uint32_t page : held) check(page < pool.pages && mapped[page / pool.size], "a page without memory", at);
            before = held;
        }
        check(at == end, "there should be no more steps", at);
    }
    check(at == got.size(), "there should be no more answers", wanted.size());
    std::printf("%zu pools: %ld slabs got memory and %ld lost it, %ld times several at once, %ld weren't let go because they were "
        "in use; %ld times slots took pages or gave them back, and %ld times there were too few\n", pools.size(), added, taken_away,
        together, in_use, given, no_room);
    std::printf("[PASS] %zu questions: %ld times slabs were needed, %ld times fewer after a refusal, %ld times none, "
        "%ld times all together weren't enough or just enough; %ld times slabs could go, %ld of them under pressure, "
        "and %ld times none; %ld slabs at most\n",
        wanted.size(), grows, bare, none, too_few, shrinks, pressed, stays, most);
}
