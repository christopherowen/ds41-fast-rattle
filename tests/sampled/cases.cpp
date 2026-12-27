// Feed the pinned C++ implementation already-reduced rows, with a minimal request and donor registry.
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <utility>
#include "ds41_numeric_guard.hpp"

namespace ds41::runtime {
#include "output.inc"
}

using ds41::numeric_guard::Fault;

struct ActiveReq {
    struct { uint64_t seed; } params;
    int32_t generated = 0, slot_id = 1, next_pos = 0;
    struct {
        bool enabled;
        bool active() const { return enabled; }
    } grammar;
    struct { int32_t donor_slot; uint64_t donor_serial; } share_link;
#include "state.inc"
};

#include "check.inc"
#include "fault.inc"

struct Parked {
    bool occupied;
    bool is_parked(int slot) const { assert(slot == 2); return occupied; }
    uint64_t parked_serial(int slot) const { assert(occupied && slot == 2); return 91; }
};
struct Engine { Parked parked_mgr; };
struct Result { bool blame; int32_t donor; };

static Result decide(ActiveReq req, int slot, bool occupied, uint64_t serial) {
    req.share_link = {slot, serial};
    Engine registry{{occupied}};
    auto* engine = &registry;
    std::pair<int, ActiveReq> entry{1, req};
    auto* it = &entry;
#include "donor.inc"
    return {numerical_fault, suspect_donor};
}

// Independent input labels. Adjacent encodings make the strict comparisons observable.
struct Example { uint64_t bits; int group; };
constexpr Example examples[] = {
    {0x0000000000000000ULL,0}, {0x8000000000000000ULL,0},
    {0x0000000000000001ULL,0}, {0x8000000000000001ULL,0},
    {0x3ff0000000000000ULL,0}, {0xbff0000000000000ULL,0},
    {0xfe031cfd3999f7afULL,0}, {0xfe031cfd3999f7b0ULL,1}, {0xfe031cfd3999f7b1ULL,1},
    {0xfe37e43c8800759cULL,1}, {0xffefffffffffffffULL,1},
    {0x7e37e43c8800759bULL,0}, {0x7e37e43c8800759cULL,2}, {0x7e37e43c8800759dULL,2},
    {0x7fefffffffffffffULL,2}, {0x7ff0000000000000ULL,2}, {0xfff0000000000000ULL,2},
    {0xfff0000000000001ULL,2}, {0xfff7ffffffffffffULL,2}, {0xfff8000000000000ULL,2},
    {0xffffffffffffffffULL,2}, {0x7ff8000000000000ULL,2}, {0x7fffffffffffffffULL,2},
    {0x7ff8000000000001ULL,2}, {0xfff8000000000001ULL,2}, {0x7ff0000000000001ULL,2},
};

int main(int argc, char** argv) {
    static_assert(std::numeric_limits<double>::is_iec559);
    assert(argc == 2);
    const bool hook = argv[1][0] == '1';
    uint64_t id = 0;
    for (int prior = 0; prior < 4; ++prior)
    for (bool active : {false, true})
    for (int seed : {37, 38})
    for (int generated : {15, 16, 17})
    for (auto [bits, group] : examples) {
        ActiveReq req{};
        req.fault = static_cast<Fault>(prior);
        req.grammar.enabled = active;
        req.params.seed = seed;
        req.generated = generated;
        req.next_pos = 256 + generated;
        const bool injected = hook && seed == 37 && generated >= 16;
        const ds41::runtime::TokenSampleOutput row{17, std::bit_cast<double>(bits)};
        assert(row.faulted() == (group != 0));
        const bool healthy = check_sampled_row(req, ++id, row);
        const auto match = decide(req, 2, true, 91);
        // Negative controls for absent, already evicted and recycled slots.
        assert(decide(req, -1, false, 91).donor == -1);
        assert(decide(req, 2, false, 91).donor == -1);
        assert(decide(req, 2, true, 90).donor == -1);
        assert(match.donor == -1 || match.donor == 2);
        std::cout << prior << ' ' << active << ' ' << injected << ' ' << group << ' '
                  << healthy << ' ' << static_cast<int>(req.fault) << ' ' << match.blame << ' '
                  << (match.donor == 2) << ' ' << bits << ' ' << hook << ' ' << seed << ' '
                  << generated << '\n';
    }
    assert(id == 1248 && std::cout.good());
}
