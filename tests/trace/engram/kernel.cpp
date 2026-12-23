// Lets the stand-in for the GPU (`tests/trace/recorder.hpp`) do what the kernel `decode_rows` does, with ds41-fast's
// own functions for the CPU. Loaded in front of `engram_disk`, whose rows are then real ones.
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
    });
}
}  // namespace
