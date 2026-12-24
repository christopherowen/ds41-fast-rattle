// Lets the kernels of some modules really run, on the CPU: `tests/ptx/interpret.cpp` carries out their PTX. With this
// in the stand-in for the driver, four movers on one machine can exchange something over the ring.
//
// TRACE_LIVE has names of kernels, with commas between them. All kernels in the modules of these run. A launch ends when
// its kernel has, so whatever a kernel waits for has to come from another process or thread.
//
// Kernels of other modules don't run, as they would take hours. Some of these write to the ring's memory, and say so
// there themselves. If the ring's kernels run, then `bells` does that for them, but the numbers are what lay there. It
// knows those of prompts of more than 32 rows and of decode passes of up to 8, and stops at any other.
//
// With TRACE_NO_COPIES=1 the ring's kernels that only copy or add, and touch no flag, don't run either. Of other modules
// only the kernels in TRACE_LIVE do, and `bells` has the rest. The interpreter takes seconds for a hundred rows of
// these, and hours for a long prompt.
#include "recorder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

extern "C" {
const char* px_error();
void* px_open(const char* path);
const char* px_params(void* module, const char* kernel);
int px_run(void* module, const char* kernel, const int* grid, const int* block, const void* params, uint64_t nparams,
           uint64_t shared, const uint64_t* buffers, int count, const char* names, int jobs, uint64_t limit, int flip,
           int reverse, int races, uint64_t seed, uint64_t* ran);
}

namespace {

std::map<std::string, void*> modules;   // by the symbol of a kernel
std::set<std::string> flags_only;       // the symbols that run with TRACE_NO_COPIES
std::mutex one_at_a_time;               // the interpreter keeps its last error and other things for all

[[noreturn]] void stop(const std::string& what) {
    std::fprintf(stderr, "live: %s\n", what.c_str());
    std::_Exit(3);
}

// Each kernel's symbol: the word after `.entry`.
std::vector<std::string> symbols(const std::string& text) {
    std::vector<std::string> all;
    for (size_t at = 0; (at = text.find(".entry", at)) != std::string::npos;) {
        const size_t start = text.find_first_not_of(" \t\n", at + 6), end = text.find_first_of("( \t\n{", start);
        if (end == std::string::npos) break;
        all.push_back(text.substr(start, end - start));
        at = end;
    }
    return all;
}

// The control block and the GPU's state, as `kernels/ring/src/state.rs` has them.
struct Order { std::atomic<uint32_t> op, flags; std::atomic<uint64_t> count; std::atomic<uint32_t> width, extra; };
struct alignas(128) Flag { std::atomic<uint64_t> seq; };
struct Slot {
    Flag ready, done;
    alignas(128) Order order;
    Flag sent, aux_ready, arrived[3][2], first_arrived[3][2], phase_ready[3], wave_ready[4], rest[52];
};
struct Control {
    std::atomic<uint64_t> seq, first_seq;
    std::atomic<uint32_t> rank, world, slot_count, fault;
    alignas(128) Slot slots[3];
};
struct State {
    uint64_t seq, first_seq;
    uint32_t rank, failed;
    uint64_t send[3], receive[3][3], aux[3], balance_from, receive_bytes;
    uint32_t direct, balance, op[3], flags[3];
    uint64_t wave_seq;
    uint32_t wave_slot;
};
static_assert(offsetof(Slot, order) == 256 && offsetof(Slot, sent) == 384 && offsetof(Slot, arrived) == 640);
static_assert(offsetof(Slot, wave_ready) == 2560 && sizeof(Slot) == 9728 && offsetof(Control, slots) == 128);
static_assert(offsetof(State, direct) == 160 && offsetof(State, wave_seq) == 192);

// `State::signal`, after the kernel has waited until the card has read what the slot last sent: `wait_for_credit`.
void ring(Control* control, State* state, uint32_t op, uint32_t flags, uint64_t count, uint32_t width) {
    const uint64_t seq = state->seq + 1, turn = seq - state->first_seq;
    const uint32_t at = (turn - 1) % 3;
    Slot& slot = control->slots[at];
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (turn > 3 && slot.sent.seq.load(std::memory_order_acquire) + 3 < seq) {
        if (control->fault.load() != 0) return;
        if (std::chrono::steady_clock::now() > end) stop("the ring's slot doesn't get free");
        std::this_thread::yield();
    }
    if (state->failed != 0) return;
    state->seq = seq;
    state->op[at] = op;
    state->flags[at] = flags;
    control->seq = seq;
    slot.order.op = op;
    slot.order.flags = flags & ~(1u << 31);
    slot.order.count = count;
    slot.order.width = width;
    slot.ready.seq.store(seq, std::memory_order_release);
}

// What a kernel that doesn't run would tell the ring, or nothing if it has nothing to do with it.
std::function<void()> bells(const trace::Launch& l) {
    const auto& sizes = l.kernel->sizes;
    // An argument, counted from the last one, which is 1. A slice is two of them.
    const auto last = [&](size_t back) {
        uint64_t value = 0;
        if (back > sizes.size() || sizes[sizes.size() - back] > 8) stop(l.kernel->name + " has other arguments");
        std::memcpy(&value, l.arguments[sizes.size() - back], sizes[sizes.size() - back]);
        return value;
    };
    const auto begins = [&](const char* with) { return l.kernel->name.rfind(with, 0) == 0; };
    const auto has = [&](const char* some) { return l.kernel->name.find(some) != std::string::npos; };
    const auto control = [&](size_t back) { return reinterpret_cast<Control*>(last(back)); };
    const auto state = [&](size_t back) { return reinterpret_cast<State*>(last(back)); };
    constexpr uint32_t gather_bf16 = 7, floats = 4, halves = 2, hidden = 5120;
    if (begins("last_") && has("_waves")) {
        if (last(9) != 1 || last(7) != 1) stop(l.kernel->name + " has other arguments");
        return [control = control(10), state = state(8)] {
            Slot& slot = control->slots[state->wave_slot];
            for (Flag& wave : slot.wave_ready) wave.seq.store(state->wave_seq, std::memory_order_release);
        };
    }
    // `project_share` counts its blocks together with these, and whichever is last rings. Here it is always this one.
    if (begins("project_queries_") && last(16) == 1) {
        const uint64_t count = last(9) ? last(9) : last(6) * (last(5) + last(4));
        return [control = control(19), state = state(17), flags = last(11), count] {
            ring(control, state, gather_bf16, uint32_t(flags), count, halves);
        };
    }
    if (begins("few_8") && last(9) == 1 && last(1) == 1) {
        if (last(19) != hidden) stop(l.kernel->name + " has other arguments");
        return [control = control(12), state = state(10), op = last(3), flags = last(2), rows = last(20)] {
            ring(control, state, uint32_t(op), uint32_t(flags), rows * hidden, floats);
        };
    }
    if (begins("down_") && has("_8") && !has("_by_") && last(10) == 1) {
        if (last(14) != 1 || last(15) != hidden) stop(l.kernel->name + " has other arguments");
        return [control = control(13), state = state(11), op = last(5), flags = last(4), rows = last(3)] {
            ring(control, state, uint32_t(op), uint32_t(flags), rows * hidden, floats);
        };
    }
    // With more rows these two begin with waves of their own, or go on with those that a kernel of the ring began.
    if ((begins("up_early") && !has("_8") && last(12) == 1 && last(13) == 2) || (begins("many_") && last(22) == 1)) {
        stop("nobody rings here for " + l.kernel->name);
    }
    return {};
}

}  // namespace

namespace trace {

void read_code(const char* code, size_t length) {
    static const std::string wanted = [] { const char* it = std::getenv("TRACE_LIVE"); return std::string(it ? it : ""); }();
    const std::string text(code, length);
    const auto all = symbols(text);
    std::istringstream names(wanted);
    bool is_wanted = false, is_ring = false;
    for (std::string name; std::getline(names, name, ',');) {
        if (std::find(all.begin(), all.end(), name) == all.end()) continue;
        is_wanted = true;
        is_ring |= name == "wait_for_credit";
        flags_only.insert(name);
    }
    if (!is_wanted) return;
    for (const auto& symbol : all) {
        const auto copies = {"stage_", "gather_", "take_", "add_", "widen_", "join_"};
        const auto begins = [&](const char* with) { return symbol.rfind(with, 0) == 0; };
        if (is_ring && std::none_of(copies.begin(), copies.end(), begins)) flags_only.insert(symbol);
    }
    // The interpreter reads a file.
    char path[] = "/tmp/live-XXXXXX";
    const int file = mkstemp(path);
    if (file < 0 || write(file, text.data(), text.size()) != static_cast<ssize_t>(text.size())) stop("no space in /tmp");
    close(file);
    void* module = px_open(path);
    unlink(path);
    if (!module) stop(px_error());
    for (const auto& symbol : all) modules[symbol] = module;
}

std::function<void()> ran(const Launch& l) {
    const auto found = modules.find(l.kernel->symbol);
    if (found == modules.end()) return modules.empty() ? std::function<void()>{} : bells(l);
    static const bool no_copies = std::getenv("TRACE_NO_COPIES") != nullptr;
    if (no_copies && flags_only.count(found->first) == 0) return bells(l);
    void* module = found->second;
    const std::string& symbol = found->first;
    std::string places;
    {
        std::lock_guard<std::mutex> guard(one_at_a_time);
        const char* told = px_params(module, symbol.c_str());
        if (!told) stop(symbol + ": " + px_error());
        places = told;
    }
    // A line with the sizes of its blocks, and then one for each parameter: its name, its place and its size.
    std::istringstream lines(places);
    std::string line, name;
    std::getline(lines, line);
    std::vector<uint8_t> params;
    for (size_t i = 0; std::getline(lines, line); ++i) {
        size_t at = 0, size = 0;
        std::istringstream(line) >> name >> at >> size;
        if (i >= l.kernel->sizes.size() || l.kernel->sizes[i] != size) stop(symbol + " has other parameters");
        params.resize(std::max(params.size(), at + size));
        std::memcpy(params.data() + at, l.arguments[i], size);
    }
    const std::vector<int> grid(l.grid, l.grid + 3), block(l.block, l.block + 3);
    return [=, shared = l.shared] {
        std::vector<uint64_t> places;
        std::string names;
        for (const auto& [start, bytes] : buffers()) {
            places.insert(places.end(), {start, bytes, 1});
            names += std::to_string(names.size()) + "\n";
        }
        uint64_t count = 0;
        const int jobs = std::min<int>(2, grid[0] * grid[1] * grid[2]);
        std::lock_guard<std::mutex> guard(one_at_a_time);
        if (px_run(module, symbol.c_str(), grid.data(), block.data(), params.data(), params.size(), shared,
                   places.data(), static_cast<int>(places.size() / 3), names.c_str(), jobs, uint64_t{1} << 40, -1, 0,
                   0, 0, &count) != 0) {
            stop(symbol + ": " + px_error());
        }
    };
}

}  // namespace trace
