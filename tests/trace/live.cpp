// Lets the kernels of some modules really run, on the CPU: `tests/ptx/interpret.cpp` carries out their PTX. With this
// in the stand-in for the driver, four movers on one machine can exchange something over the ring.
//
// TRACE_LIVE has names of kernels, with commas between them. All kernels in the modules of these run. `*` stands for
// all modules, and `-` before a name leaves out that kernel. Of the others, some send to the other ranks: `sends.cpp`
// does that part of them. A launch ends when its kernel has, so whatever a kernel waits for has to come from another
// process or thread.
//
// TRACE_COPY=1 makes all copies real, also big ones. They are if TRACE_LIVE starts with `*`.
//
// TRACE_CHANGE=FILE makes a mistake in one kernel, to see who notices. The file has the kernel's name in the first
// line, and in the next two some text of its PTX, and what takes the place of the last such text in that kernel.
//
// With TRACE_NO_COPIES=1 the ring's kernels that only copy or add, and touch no flag, don't run, and of other modules
// only the kernels in TRACE_LIVE do. `sends.cpp` has the rest. The interpreter takes seconds for a hundred rows of what
// is left out then, and hours for a long prompt. The kernels that wait and meanwhile ask the cache for the next weights
// then only wait: 224 of their 256 threads do nothing else, and that takes ten times as long as the rest of a pass.
//
// TRACE_LIVE has the names of kernels, for those of ds41-fast without what nvcc adds to them. A template's name stands
// for all that are made of it.
//
// TRACE_RAN=FILE gets a line when such a kernel starts, and one when it has ended: the time in seconds, and its name.
#include "recorder.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

void note(const char* what, const std::string& symbol, uint64_t instructions) {
    static std::FILE* const file = [] {
        const char* const path = std::getenv("TRACE_RAN");
        return path ? std::fopen(path, "w") : nullptr;
    }();
    if (!file) return;
    // The other clock may go slower, see `verbs/slow.cpp`.
    const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::fprintf(file, "%.3f %s %s %lu\n", now, what, symbol.c_str(), static_cast<unsigned long>(instructions));
    std::fflush(file);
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

}  // namespace

namespace trace {

// Makes the mistake that TRACE_CHANGE asks for, if the kernel is in this module.
static void change(std::string& text) {
    static const char* const path = std::getenv("TRACE_CHANGE");
    if (!path) return;
    std::ifstream file(path);
    std::string name, from, to;
    if (!std::getline(file, name) || !std::getline(file, from) || from.empty()) stop("TRACE_CHANGE has no change");
    std::getline(file, to);
    const size_t start = text.find(".entry " + name + "(");
    if (start == std::string::npos) return;
    const size_t end = text.find("\n}", start), at = text.rfind(from, end);
    if (at == std::string::npos || at < start) stop(name + " has nothing like `" + from + "`");
    text.replace(at, from.size(), to);
    std::fprintf(stderr, "live: %s has a mistake now\n", name.c_str());
}

void read_code(const char* code, size_t length) {
    static const std::string wanted = [] {
        const char* it = std::getenv("TRACE_LIVE");
        // If all kernels run, the weights count too.
        if ((it && *it == '*') || std::getenv("TRACE_COPY")) copy_too([](size_t) { return true; });
        return std::string(it ? it : "");
    }();
    std::string text(code, length);
    change(text);
    const auto all = symbols(text);
    std::istringstream names(wanted);
    std::set<std::string> left_out;
    bool is_wanted = false, is_ring = false;
    for (std::string name; std::getline(names, name, ',');) {
        if (name.empty()) continue;
        if (name[0] == '-') { left_out.insert(name.substr(1)); continue; }
        if (name == "*") { is_wanted = true; continue; }
        // nvcc puts the length of a name before it, and what kind of arguments it has around it.
        const std::string inside = std::to_string(name.size()) + name;
        for (const auto& symbol : all) {
            if (symbol != name && (symbol.rfind("_Z", 0) != 0 || symbol.find(inside) == std::string::npos)) continue;
            is_wanted = true;
            is_ring |= name == "wait_for_credit";
            flags_only.insert(symbol);
        }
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
    for (const auto& symbol : all) {
        if (!left_out.count(symbol)) modules[symbol] = module;
    }
}

std::function<void()> ran(const Launch& l) {
    const auto found = modules.find(l.kernel->symbol);
    if (modules.empty()) return {};
    static const bool no_copies = std::getenv("TRACE_NO_COPIES") != nullptr;
    if (found == modules.end() || (no_copies && flags_only.count(l.kernel->symbol) == 0)) {
        auto send = alone && alone() ? nullptr : sent(l);
        if (!send) return {};
        return [send, symbol = l.kernel->symbol] {
            note("starts", symbol, 0);
            send();
            note("sent", symbol, 0);
        };
    }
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
    const std::string fetches = "_and_fetch";
    const bool only_waits = no_copies && symbol.size() > fetches.size() &&
        symbol.compare(symbol.size() - fetches.size(), fetches.size(), fetches) == 0;
    for (size_t i = 0; std::getline(lines, line); ++i) {
        size_t at = 0, size = 0;
        std::istringstream(line) >> name >> at >> size;
        if (i >= l.kernel->sizes.size() || l.kernel->sizes[i] != size) stop(symbol + " has other parameters");
        params.resize(std::max(params.size(), at + size));
        std::memcpy(params.data() + at, l.arguments[i], size);
        // The lengths of `first` and `second`, and `head_bytes` where there is one. A slice is an address and a length.
        if (only_waits && (i == 5 || i == 7 || i == 14)) std::memset(params.data() + at, 0, size);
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
        note("starts", symbol, 0);
        if (px_run(module, symbol.c_str(), grid.data(), block.data(), params.data(), params.size(), shared,
                   places.data(), static_cast<int>(places.size() / 3), names.c_str(), jobs, uint64_t{1} << 40, -1, 0,
                   0, 0, &count) != 0) {
            stop(symbol + ": " + px_error());
        }
        note("ended", symbol, count);
    };
}

}  // namespace trace
