// Stand-ins for the ring's sums where the other three ranks only leave a line (`hooks.hpp`), for the stand-in whose
// kernels can run. With TRACE_SUMS=1 a sum brings numbers that look like chance. They are the same for ds41-fast and
// for the mover, as long as both ask for the same sums in the same order. So the kernels of the streams have something
// to add, and after each layer the rows are other ones. With each phase it starts again, so that a prompt that comes
// twice gets the same numbers twice.
//
// The ring's own kernel that adds a sum to the streams (`*_sum_mix`) isn't there either. Here the rows after it are
// those before it with some other bits. A swap gives a rank its own rows back.
#include "recorder.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr size_t kHidden = 5120, kStreams = 4 * kHidden;

uint32_t chance(uint64_t sum, uint64_t at) {
    uint64_t x = (sum << 40 ^ at) + 0x9e3779b97f4a7c15u;
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9u;
    x = (x ^ x >> 27) * 0x94d049bb133111ebu;
    return static_cast<uint32_t>(x >> 32);
}
// The upper half of a float between 1/8 and 1, or the same below zero.
uint16_t number(uint64_t sum, uint64_t at) {
    const uint32_t bits = chance(sum, at);
    return static_cast<uint16_t>(0x3e00 + bits % 0x180 + (bits >> 31 << 15));
}

}  // namespace

namespace trace {

bool alone() {
    static const bool yes = std::getenv("TRACE_SUMS") != nullptr;
    return yes;
}

std::function<void()> told(const std::string& name, const void* const* addresses, const uint64_t* numbers, int count) {
    static uint64_t sums = 0;
    if (name == "phase") sums = 0;
    if (!alone() || count == 0) return {};
    void* const first = const_cast<void*>(addresses[0]);
    size_t values = 0;
    if (name == "ring sum_bf16" || name == "ring placed_sum") values = numbers[1];
    if (name == "ring two_waves_sum" || name == "ring wave_sum") values = numbers[1] * kHidden;
    if (values != 0) {
        return [=] {
            ++sums;
            for (size_t i = 0; i < values; ++i) {
                const uint32_t bits = static_cast<uint32_t>(number(sums, i)) << 16;
                std::memcpy(static_cast<uint8_t*>(first) + 4 * i, &bits, 4);
            }
        };
    }
    if (name == "ring w2_sum" || name == "ring w2_sum_band") {
        // Each row of a band has `columns` numbers, from column `from` on. From row `split` on they go elsewhere.
        const size_t all = numbers[3], row = numbers[4], columns = numbers[5], from = numbers[6], split = numbers[7];
        auto* const to = static_cast<uint16_t*>(const_cast<void*>(addresses[1]));
        auto* const other = static_cast<uint16_t*>(const_cast<void*>(addresses[2]));
        return [=] {
            ++sums;
            for (size_t i = 0; i < all; ++i) {
                const size_t r = i / columns;
                uint16_t* const start = split != 0 && r >= split ? other + (r - split) * row : to + r * row;
                start[from + i % columns] = number(sums, i);
            }
        };
    }
    if (count > 11 && name.size() > 8 && name.compare(name.size() - 8, 8, "_sum_mix") == 0) {
        const size_t rows = numbers[11];
        auto* const next = static_cast<uint16_t*>(const_cast<void*>(addresses[5]));
        return [=] {
            ++sums;
            const auto* const before = static_cast<const uint16_t*>(first);
            for (size_t i = 0; i < rows * kStreams; ++i) next[i] = before[i] ^ (chance(sums, i) & 0x7f);
        };
    }
    if (name == "ring swap") {
        void* const to = const_cast<void*>(addresses[1]);
        return [=, bytes = numbers[2]] { std::memmove(to, first, bytes); };
    }
    // Rows that no sum changes would keep what an earlier pass left there, and both programs would agree on that.
    if (name.rfind("ring ", 0) == 0 && name.find("sum") != std::string::npos) {
        std::fprintf(stderr, "sums.cpp has no numbers for %s\n", name.c_str());
        std::abort();
    }
    return {};
}

}  // namespace trace
