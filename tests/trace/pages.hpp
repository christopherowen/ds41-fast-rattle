// The memory of a GB10 for `driver.cpp`, as far as whoever sorts its pages can see it.
//
// Each piece of memory that a program takes has pages of 2 MiB. The driver gives out last what it has never given out,
// and first what came back last. A page has one of two kinds, and the kernel that reads sets of pages says that a set
// of one kind is read faster. TRACE_PAGES says what sort of memory it is: `two` kinds, `one`, or `none`, where every
// set is read slowly, and the times say nothing about the pages.
//
// TRACE_ROOM=MIB: so much more than `TRACE_MEMINFO` says is free until the weights come, less what was taken.
// `memory.cpp` tells the program, and has to be in LD_PRELOAD. Both know when the weights come: that is the first big
// copy. From then on only the file counts, since this has no room for 80 GB, and nobody shall fill the computer with
// rows of the Engram.
//
// TRACE_OTHERS=MIB: once the program has taken 300 pieces, others take so much at once.
//
// TRACE_PAGES_OUT=FILE: at its end the program leaves there how many pieces of memory it still has, how many MiB were
// always free with TRACE_ROOM, and a line for each range of addresses with the pages that are there, one after the other.
#pragma once
#include "recorder.hpp"

#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace trace {
constexpr uint64_t kGranule = 2u << 20;

// Memory without an address. The driver may have to keep it until it isn't mapped any more.
struct Piece { uint64_t bytes; std::vector<uint32_t> pages; bool is_mapped, is_released; };
// Where some of it is. It is open when the GPU may use it.
struct Place { uint64_t bytes, handle; bool is_open; };

struct Memory {
    std::map<uint64_t, uint64_t> ranges;             // reserved addresses, and their bytes
    std::map<uint64_t, Place> places;
    std::map<uint64_t, Piece> pieces;                // by their handles
    uint64_t next_handle = 0;
    std::vector<uint32_t> back;                      // pages that came back. The last one goes out first
    uint32_t next_page = 0;
    bool is_before = true;                           // before the weights
    uint64_t taken = 0;                              // KiB, with what the driver needs for each piece
    long long least = INT64_MAX;                     // KiB that were free when the least was
};
Memory& memory() { static auto* it = new Memory; return *it; }

// In KiB. A piece costs about 26 KiB more than it has.
uint64_t costs(const Piece& piece) { return (piece.bytes >> 10) + 26; }

uint64_t take_piece(uint64_t bytes) {
    auto& all = memory();
    Piece piece{bytes, {}, false, false};
    for (uint64_t left = bytes / kGranule; left; --left) {
        if (all.back.empty()) { piece.pages.push_back(all.next_page++); continue; }
        piece.pages.push_back(all.back.back());
        all.back.pop_back();
    }
    all.taken += costs(piece);
    all.pieces[++all.next_handle] = std::move(piece);
    return all.next_handle;
}

// If nobody needs it any more.
void end_piece(uint64_t handle) {
    auto& all = memory();
    const auto& piece = all.pieces.at(handle);
    if (piece.is_mapped || !piece.is_released) return;
    all.taken -= costs(piece);
    all.back.insert(all.back.end(), piece.pages.rbegin(), piece.pages.rend());
    all.pieces.erase(handle);
}

// Tells `memory.cpp` how much more is free than its file says.
void tell_free() {
    static const auto tell = reinterpret_cast<bool (*)(long long)>(dlsym(RTLD_DEFAULT, "trace_free_kib"));
    static const char* const room = std::getenv("TRACE_ROOM");
    auto& all = memory();
    if (!tell || !room) return;
    static const char* const others = std::getenv("TRACE_OTHERS");
    const long long gone = others && all.next_handle > 300 ? std::atoll(others) * 1024 : 0;
    const long long left = std::atoll(room) * 1024 - static_cast<long long>(all.taken) - gone;
    if (all.is_before && left < all.least) all.least = left;
    if (!tell(all.is_before ? left : 0)) {
        std::fprintf(stderr, "trace: more memory is taken than there is, and Linux would end the process\n");
        std::_Exit(3);
    }
}

uint32_t scattered(uint64_t number) {
    number = (number ^ number >> 31) * 0x9e3779b97f4a7c15u;
    number = (number ^ number >> 29) * 0xbf58476d1ce4e5b9u;
    return static_cast<uint32_t>(number >> 32);
}

// Which sort of memory this is.
char sort_of_memory() {
    static const char* const which = std::getenv("TRACE_PAGES");
    return which && *which ? *which : 't';
}
// 0 or 1. The kinds change every few pages, and are not equally frequent.
int kind_of(uint32_t page) { return sort_of_memory() == 't' && scattered(page / 5 + 1) % 100 < 44; }

// The page at an address, or one that depends on the address if it is a plain buffer.
uint32_t page_at(uint64_t address) {
    auto& all = memory();
    auto place = all.places.upper_bound(address);
    if (place != all.places.begin() && address < (--place)->first + place->second.bytes) {
        return all.pieces.at(place->second.handle).pages[(address - place->first) / kGranule];
    }
    return 1u << 30 | (address / kGranule & 0xfffffff);
}

// How many ns a GB10 takes for a set of pages. The noise is that of `tests/test_page_sort_host.cpp` of ds41-fast, whose
// author measured it: a bell curve, and one pair in twelve is up to 1.1 us late. With noise that has sharp ends instead,
// the sorter of ds41-fast gives up now and then.
double time_of(const std::vector<uint32_t>& pages) {
    uint64_t ones = 0, all = 0;
    for (const uint32_t page : pages) { ones += kind_of(page); all += scattered(page + 7ull); }
    const auto part = [&](uint32_t which) { return scattered(all * 8 + which) * 0x1p-32; };
    const double unlike = std::fabs(2.0 * ones / pages.size() - 1.0);
    const double slower = sort_of_memory() == 'n' ? 0.2 * part(0) : 0.086 * (1.0 - unlike * unlike * unlike);
    const double bell = part(1) + part(2) + part(3) + part(4) - 2.0;
    const double late = pages.size() == 2 && part(5) < 0.08 ? part(6) : 0.0;
    return 8150.0 * pages.size() * (1.0 + slower) + 277.0 * std::sqrt(pages.size() / 2.0) * bell + 1100.0 * late;
}

// What the kernel leaves behind that reads `sets` sets, one after the other: after each, the clock. The trace says which
// pages these were.
void read_sets(uint64_t memory_at, const uint32_t* pages, uint64_t sets, uint64_t per_set, uint64_t* clocks) {
    const Guard guard(whole_lock());
    uint64_t all = 0, sum = 14695981039346656037u;
    std::vector<uint32_t> set(per_set);
    for (uint64_t i = 0; i < sets; ++i) {
        for (uint64_t k = 0; k < per_set; ++k) {
            set[k] = page_at(memory_at + pages[i * per_set + k] * kGranule);
            sum = (sum ^ set[k]) * 1099511628211u;
        }
        all += static_cast<uint64_t>(time_of(set));
        clocks[i + 1] = all;
    }
    step(nullptr, "read " + std::to_string(sets) + " sets of " + std::to_string(per_set) + " pages: "
         + std::to_string(sum % 1000000007));
    pass_time(static_cast<double>(all) * 1e-6);
}

// The first big copy brings the weights.
void weights_come() {
    auto& all = memory();
    const Guard guard(whole_lock());
    if (!all.is_before) return;
    all.is_before = false;
    tell_free();
}

// Whether all of these addresses have memory that may be used. Everything else than a range has it.
bool has_memory(uint64_t address, uint64_t bytes) {
    auto& all = memory();
    const Guard guard(whole_lock());
    const auto range = all.ranges.upper_bound(address);
    if (range == all.ranges.begin() || address >= std::prev(range)->first + std::prev(range)->second) return true;
    for (auto place = all.places.upper_bound(address); bytes != 0; ++place) {
        if (place == all.places.begin()) return false;
        const auto& [start, it] = *std::prev(place);
        if (!it.is_open || address < start || address >= start + it.bytes) return false;
        const uint64_t here = std::min(bytes, start + it.bytes - address);
        address += here;
        bytes -= here;
    }
    return true;
}

void write_pages() {
    auto& all = memory();
    FILE* file = std::fopen(std::getenv("TRACE_PAGES_OUT"), "w");
    if (!file) { std::perror("TRACE_PAGES_OUT"); return; }
    std::fprintf(file, "%zu %lld\n", all.pieces.size(), all.least >> 10);
    for (const auto& [start, bytes] : all.ranges) {
        for (auto it = all.places.lower_bound(start); it != all.places.end() && it->first < start + bytes; ++it) {
            for (const uint32_t page : all.pieces.at(it->second.handle).pages) std::fprintf(file, "%u ", page);
        }
        std::fprintf(file, "\n");
    }
    std::fclose(file);
}

template <class T>
T word(const std::vector<std::vector<uint8_t>>& given, size_t which) {
    T value{};
    std::memcpy(&value, given.at(which).data(), std::min(sizeof value, given[which].size()));
    return value;
}

const bool pages_are_ready = [] {
    // That of ds41-fast has the numbers of the pages from address 0 on, and two logarithms.
    result_of("read_tests_kernel", [](const std::vector<std::vector<uint8_t>>& given) {
        read_sets(0, word<const uint32_t*>(given, 0), word<uint32_t>(given, 1), 1ull << word<uint32_t>(given, 2),
                  word<uint64_t*>(given, 7));
    });
    result_of("read_sets", [](const std::vector<std::vector<uint8_t>>& given) {
        read_sets(word<uint64_t>(given, 0), word<const uint32_t*>(given, 2), word<uint32_t>(given, 10),
                  word<uint32_t>(given, 11), word<uint64_t*>(given, 6));
    });
    if (std::getenv("TRACE_PAGES_OUT")) std::atexit(write_pages);
    tell_free();
    return true;
}();
}  // namespace trace
