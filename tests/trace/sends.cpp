// The sends of the kernels that don't run in a stand-in with `live.cpp`: those that multiply rows with the weights of
// the experts and of the attention's last product, and then tell the ring's thread that the results are in the slab.
// They are too slow to be interpreted. Without their sends, the next kernel of the ring waits until it gives up.
//
// Here they only do that last part, as `kernels/moe/src/wire.rs` has it. They send what lies in the slab, so that this
// shows who sends and who waits, and nothing about the numbers.
#include "recorder.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kSlots = 3, kHidden = 5120;
constexpr uint32_t kTwoWaves = 12, kEarlyReader = 1u << 31;

// A word at `offset`. The offsets are those that `kernels/ring/src/state.rs` checks for `Control`, `Slot` and `State`.
template <class T> T& word(uint64_t start, size_t offset) { return *reinterpret_cast<T*>(start + offset); }
template <class T> void ring_bell(uint64_t start, size_t offset, T value) {
    __atomic_store_n(&word<T>(start, offset), value, __ATOMIC_RELEASE);
}

struct Ring {
    uint64_t control, state;

    uint32_t& failed() const { return word<uint32_t>(state, 20); }
    uint64_t& seq() const { return word<uint64_t>(state, 0); }
    size_t slot_of(uint64_t seq) const { return (seq - word<uint64_t>(state, 8) - 1) % kSlots; }
    uint64_t slot(size_t at) const { return control + 128 + 9728 * at; }

    // `State::wait_for_credit`: until the network card has read what the slot of `next` last sent.
    bool has_room(uint64_t next) const {
        if (failed()) return false;
        if (word<uint32_t>(state, 160) == UINT32_MAX) {
            word<uint32_t>(state, 164) = word<uint32_t>(control, 36);
            word<uint64_t>(state, 144) = word<uint64_t>(control, 40);
            word<uint32_t>(state, 160) = word<uint32_t>(control, 32);
        }
        if (word<uint32_t>(state, 160) == 0 || next - word<uint64_t>(state, 8) <= kSlots) return !faulted();
        while (static_cast<int64_t>(__atomic_load_n(&word<uint64_t>(slot(slot_of(next)), 384), __ATOMIC_ACQUIRE) -
                                    (next - kSlots)) < 0) {
            if (faulted()) return false;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return !faulted();
    }
    bool faulted() const { return __atomic_load_n(&word<uint32_t>(control, 28), __ATOMIC_ACQUIRE) != 0; }

    // `State::signal`, and `Wire::begin` for two waves.
    void order(uint32_t op, uint32_t flags, uint32_t rows, uint32_t split) const {
        const uint64_t next = seq() + 1;
        if (!has_room(next)) { failed() = 1; return; }
        const size_t at = slot_of(next);
        const uint64_t slot = this->slot(at);
        word<uint32_t>(slot, 256) = op;
        word<uint32_t>(slot, 260) = flags & ~kEarlyReader;
        word<uint64_t>(slot, 264) = rows * kHidden;
        word<uint32_t>(slot, 272) = 4;
        word<uint32_t>(state, 168 + 4 * at) = op;
        word<uint32_t>(state, 180 + 4 * at) = flags;
        if (op == kTwoWaves) {
            word<uint32_t>(slot, 276) = (rows & 0xFFFF) | split << 16;
            word<uint64_t>(state, 192) = next;
            word<uint32_t>(state, 200) = static_cast<uint32_t>(at);
            word<uint32_t>(state, 204) = op;
            word<uint32_t>(state, 208) = rows;
            word<uint32_t>(state, 212 + 4 * at) = rows;
            word<uint64_t>(state, 224) = next;
            word<uint32_t>(state, 240) = split;
            word<uint32_t>(state, 244 + 4 * at) = split;
        }
        seq() = next;
        ring_bell<uint64_t>(control, 0, next);
        ring_bell<uint64_t>(slot, 0, next);
    }

    // The bells of the first waves of the collective that has begun.
    void waves(int count) const {
        if (failed()) return;
        for (int wave = 0; wave < count; ++wave) {
            ring_bell<uint64_t>(slot(word<uint32_t>(state, 200)), 2560 + 128 * wave, word<uint64_t>(state, 192));
        }
    }
};

struct Arguments {
    std::vector<uint64_t> values;

    // Each slice is an address and a length.
    Ring ring(size_t at) const {
        if (values[at + 1] != 1 || values[at + 3] != 1) {
            std::fprintf(stderr, "sends: the ring isn't at argument %zu\n", at);
            std::_Exit(3);
        }
        return {values[at], values[at + 2]};
    }
    // Some kernels can also leave their results elsewhere. Then these slices are empty.
    bool has_ring(size_t at) const { return values[at + 1] != 0 || values[at + 3] != 0; }
    uint32_t operator[](size_t at) const { return static_cast<uint32_t>(values[at]); }
};

using Sends = void (*)(const Arguments&);

const std::map<std::string, Sends>& all() {
    static const Sends began = [](const Arguments& it) { it.ring(30).waves(4); };
    static const Sends begins = [](const Arguments& it) { it.ring(34).order(kTwoWaves, it[43], it[44], it[45]); };
    static const Sends both = [](const Arguments& it) { it.ring(33).waves(2); };
    static const Sends at_once = [](const Arguments& it) { it.ring(33).order(it[41], it[42], it[43], 0); };
    // Its rows go at once, or in four waves of a collective that has begun.
    static const Sends packed = [](const Arguments& it) {
        if (!it.has_ring(29)) return;
        if (it[40] & 1) it.ring(29).order(it[38], it[39], it[21], 0); else it.ring(29).waves(4);
    };
    static const std::map<std::string, Sends> those = {
        {"last_16_waves", began}, {"last_32_waves", began}, {"up_early", begins}, {"down_early_8", at_once},
        {"down_early_16", both}, {"down_early_32", both}, {"few_8_early", packed}, {"many_16_early", packed},
        {"many_32", packed}, {"many_48", packed},
    };
    return those;
}

}  // namespace

namespace trace {

std::function<void()> sent(const Launch& l) {
    const auto found = all().find(l.kernel->symbol);
    if (found == all().end()) return {};
    Arguments it;
    for (size_t i = 0; i < l.kernel->sizes.size(); ++i) {
        uint64_t value = 0;
        std::memcpy(&value, l.arguments[i], std::min<size_t>(l.kernel->sizes[i], 8));
        it.values.push_back(value);
    }
    return [send = found->second, it] { send(it); };
}

}  // namespace trace
