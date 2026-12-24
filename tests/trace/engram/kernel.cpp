// Lets the stand-in for the GPU (`tests/trace/recorder.hpp`) do what the kernel `decode_rows` does, with ds41-fast's
// own functions for the CPU. Loaded in front of `engram_disk` or `mover`, whose rows are then real ones.
//
// ENGRAM_OUT=FILE gets what each launch wrote: its address, how many numbers it has, and these.
#include "../recorder.hpp"
#include "decoded.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
uint64_t number(const std::vector<uint8_t>& argument, size_t at = 0) {
    uint64_t value = 0;
    if (argument.size() < at + 8) { std::fputs("decode_rows has other arguments\n", stderr); std::abort(); }
    std::memcpy(&value, argument.data() + at, 8);
    return value;
}

__attribute__((constructor)) void start() {
    // A block of rows has 14 MiB at most: whole tokens, each with 24 rows.
    trace::copy_too([](size_t bytes) { return bytes % (24 * 264) == 0 && bytes <= 2304 * 24 * 264; });
    // A slice is its address and its length.
    trace::result_of("decode_rows", [](const std::vector<std::vector<uint8_t>>& given) {
        if (given.size() != 4) { std::fputs("decode_rows has other arguments\n", stderr); std::abort(); }
        const auto* rows = reinterpret_cast<const uint8_t*>(number(given[0]));
        auto* out = reinterpret_cast<uint8_t*>(number(given[2]));
        const uint64_t bytes = number(given[1]), numbers = number(given[3]);
        if (bytes % 264 || bytes / 264 * 256 != numbers) {
            std::fputs("decode_rows has other sizes\n", stderr);
            std::abort();
        }
        for (uint64_t row = 0; row < bytes / 264; ++row) store::decoded(rows + 264 * row, out + 512 * row);
        static std::FILE* const told = [] {
            const char* const path = std::getenv("ENGRAM_OUT");
            return path ? std::fopen(path, "wb") : nullptr;
        }();
        if (!told) return;
        const uint64_t head[2] = {number(given[2]), numbers};
        std::fwrite(head, 8, 2, told);
        std::fwrite(out, 2, numbers, told);
        std::fflush(told);
    });
}
}  // namespace
