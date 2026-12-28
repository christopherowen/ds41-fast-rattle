#include "recorder.hpp"

#include <cxxabi.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <unordered_map>

namespace trace {
namespace {

constexpr size_t kPage = 65536;

/// What the system maps at a time: 4 KiB on most computers, and 4 or 64 KiB on a Spark.
size_t page() { static const size_t size = sysconf(_SC_PAGESIZE); return size; }

#ifndef REALLY_COPIED
#define REALLY_COPIED (4u << 20)
#endif
// Bigger copies only leave a line. TRACE_COPIED=BYTES sets another limit.
const size_t kReallyCopied = [] {
    const char* const bytes = std::getenv("TRACE_COPIED");
    return bytes ? std::strtoull(bytes, nullptr, 10) : size_t{REALLY_COPIED};
}();
bool (*also_copied)(size_t bytes) = nullptr;       // But not those that a test wants.
bool really_copied(size_t bytes) { return bytes <= kReallyCopied || (also_copied && also_copied(bytes)); }

struct Buffer { size_t bytes; const char* kind; int number; bool live; };

struct State {
    std::recursive_mutex lock;
    std::map<uint64_t, Buffer> buffers;       // An address is never used twice, so old ones stay in here.
    std::map<uint64_t, std::string> names;
    std::map<const void*, std::string> stream_names, event_names;
    std::vector<std::string> lines;
    std::unordered_map<std::string, Kernel> kernels;
    std::unordered_map<std::string, Result> results;
    std::map<std::string, long> calls;
    std::string fail_call;
    long fail_at = 0;
    std::string fail_next;  // the next one of these calls fails too
    int streams = 0, events = 0, graphs = 0, numbers = 0;
    double time = 0;                          // the GPU's, in ms
    std::string again;                        // what the last line says, if it can say it once more
    size_t times = 0, lines_then = 0;
    Stream base;
    std::set<Graph*> captured_now;
    std::set<Stream*> in_graphs;
};

State& state() {
    static State* it = [] {
        auto* s = new State;
        if (const char* fail = std::getenv("TRACE_FAIL")) {
            const std::string text(fail);
            const size_t colon = text.find(':');
            s->fail_call = text.substr(0, colon);
            s->fail_at = colon == std::string::npos ? 1 : std::atol(text.c_str() + colon + 1);
        }
        if (const char* out = std::getenv("TRACE_OUT"); out && *out)
            std::atexit([] { trace_write(std::getenv("TRACE_OUT")); });
        return s;
    }();
    return *it;
}

const std::pair<const uint64_t, Buffer>* find(uint64_t address) {
    auto& all = state().buffers;
    auto next = all.upper_bound(address);
    if (next == all.begin()) return nullptr;
    --next;
    return address < next->first + next->second.bytes ? &*next : nullptr;
}

std::string hex(uint64_t value) {
    char text[32];
    std::snprintf(text, sizeof text, "%llx", static_cast<unsigned long long>(value));
    return text;
}

// The name of a kernel's symbol: `ns::name<args>(params)` becomes `name<args>`.
std::string short_name(const std::string& symbol) {
    int status = 0;
    char* full = abi::__cxa_demangle(symbol.c_str(), nullptr, nullptr, &status);
    std::string name = status == 0 && full ? full : symbol;
    std::free(full);
    for (size_t at; (at = name.find("(anonymous namespace)::")) != std::string::npos;) name.erase(at, 23);
    int depth = 0;
    size_t end = name.size(), start = 0;
    for (size_t i = 0; i < name.size(); ++i) {
        if (name[i] == '<') ++depth;
        else if (name[i] == '>') --depth;
        else if (depth == 0 && name[i] == '(') { end = i; break; }
        else if (depth == 0 && (name[i] == ' ' || (name[i] == ':' && name[i + 1] == ':'))) start = i + (name[i] == ' '
            ? 1 : 2);
    }
    return name.substr(start, end - start);
}

std::string resolved(const std::string& line) {
    std::string out;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] != '\1') { out += line[i]; continue; }
        const size_t end = line.find('\2', i);
        const std::string text = line.substr(i + 1, end - i - 1);
        i = end;
        const uint64_t address = std::strtoull(text.c_str() + 1, nullptr, 16);
        if (text[0] == 's' || text[0] == 'e') {
            const auto& names = text[0] == 's' ? state().stream_names : state().event_names;
            const auto name = names.find(reinterpret_cast<const void*>(address));
            const int id = text[0] == 's'
                ? reinterpret_cast<Stream*>(address)->id : reinterpret_cast<Event*>(address)->id;
            out += name != names.end() ? name->second : (text[0] == 's' ? "stream" : "event") + std::to_string(id);
            continue;
        }
        const auto* buffer = find(address);
        // The nearest name at or below the address, if it is in the same buffer.
        uint64_t base = buffer->first;
        std::string name = buffer->second.kind + std::to_string(buffer->second.number);
        auto named = state().names.upper_bound(address);
        if (named != state().names.begin() && (--named)->first >= base) { base = named->first; name = named->second; }
        out += name;
        if (address != base) out += "+" + std::to_string(address - base);
    }
    return out;
}

}  // namespace

std::recursive_mutex& whole_lock() { return state().lock; }

std::string at(uint64_t address) {
    // Whether it is in a buffer is known now, but not later, when the program has given its own memory back.
    Guard guard(state().lock);
    return address == 0 ? "null" : find(address) ? "\1a" + hex(address) + "\2" : "host";
}
std::string at(const void* address) { return at(reinterpret_cast<uint64_t>(address)); }
std::string at(const Stream* s) { return "\1s" + hex(reinterpret_cast<uint64_t>(s)) + "\2"; }
std::string at(const Event* e) { return "\1e" + hex(reinterpret_cast<uint64_t>(e)) + "\2"; }

void step(Stream* s, const std::string& line, std::function<void()> effect) {
    Guard guard(state().lock);
    const std::string text = s ? line + " on " + at(s) : line;
    if (s && s->capture) {
        state().lines.push_back("| " + text);
        s->capture->steps.push_back({text, std::move(effect)});
        return;
    }
    state().lines.push_back(text);
    if (effect) effect();
}

void step_again(const std::string& line) {
    Guard guard(state().lock);
    auto& all = state();
    if (all.times == 0 || all.lines.size() != all.lines_then || all.again != line) {
        step(nullptr, line);
        all.again = line;
        all.times = 1;
    } else {
        all.lines.back() = line + " times " + std::to_string(++all.times);
    }
    all.lines_then = all.lines.size();
}

uint64_t reserve(size_t bytes, size_t multiple) {
    // A page that nobody may touch follows each buffer, so that a copy past the end stops the program.
    const size_t whole = (bytes + kPage - 1) / kPage * kPage;
    void* first = mmap(nullptr, whole + kPage + multiple, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (first == MAP_FAILED) return 0;
    const uint64_t start = (reinterpret_cast<uint64_t>(first) + multiple - 1) / multiple * multiple;
    if (mprotect(reinterpret_cast<void*>(start), whole, PROT_READ | PROT_WRITE) != 0) return 0;
    return start;
}

void* allocate(const char* kind, size_t bytes, unsigned flags) {
    Guard guard(state().lock);
    const uint64_t address = reserve(bytes ? bytes : 1, std::strcmp(kind, "range") ? 1 : 2u << 20);
    if (!address) return nullptr;
    state().buffers[address] = {bytes ? bytes : 1, kind, ++state().numbers, true};
    step(nullptr, std::string("allocate ") + kind + " " + at(address) + " " + std::to_string(bytes)
        + (flags ? " flags " + std::to_string(flags) : ""));
    return reinterpret_cast<void*>(address);
}

bool release(const char* kind, void* address) {
    Guard guard(state().lock);
    auto it = state().buffers.find(reinterpret_cast<uint64_t>(address));
    if (it == state().buffers.end() || !it->second.live || std::strcmp(it->second.kind, kind) != 0) return false;
    it->second.live = false;
    step(nullptr, std::string("free ") + kind + " " + at(address));
    mmap(address, (it->second.bytes + kPage - 1) / kPage * kPage, PROT_NONE,
         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    return true;
}

bool known(const void* address, size_t* left) {
    Guard guard(state().lock);
    const auto* buffer = find(reinterpret_cast<uint64_t>(address));
    if (!buffer || !buffer->second.live) return false;
    if (left) *left = buffer->first + buffer->second.bytes - reinterpret_cast<uint64_t>(address);
    return true;
}

bool whole(const void* address, uint64_t* start, size_t* bytes, int* number) {
    Guard guard(state().lock);
    const auto* buffer = find(reinterpret_cast<uint64_t>(address));
    if (!buffer || !buffer->second.live) return false;
    *start = buffer->first;
    *bytes = buffer->second.bytes;
    *number = buffer->second.number;
    return true;
}

Stream* stream(void* handle) {
    // Small numbers are CUDA's own names for the default streams.
    return reinterpret_cast<uint64_t>(handle) <= 2 ? &state().base : static_cast<Stream*>(handle);
}

Stream* new_stream(int priority, unsigned flags) {
    Guard guard(state().lock);
    auto* s = new Stream{++state().streams, priority, flags, nullptr};
    step(nullptr, "make " + at(s) + " priority " + std::to_string(priority) + " flags " + std::to_string(flags));
    return s;
}

Event* new_event(unsigned flags) {
    Guard guard(state().lock);
    auto* e = new Event{++state().events, flags};
    step(nullptr, "make " + at(e) + " flags " + std::to_string(flags));
    return e;
}

void record(Stream* s, Event* e) {
    Guard guard(state().lock);
    step(s, "record " + at(e));
    e->in = s->capture;
    e->when = state().time;
}

void pass_time(double ms) { state().time += ms; }
float between(const Event* from, const Event* to) { return static_cast<float>(to->when - from->when); }

void wait(Stream* s, Event* e) {
    Guard guard(state().lock);
    if (e->in && !s->capture && state().captured_now.count(e->in)) {
        s->capture = e->in;
        state().in_graphs.insert(s);
    } else if (s->capture && e->in != s->capture) {
        std::fprintf(stderr, "trace: a graph waits for event%d from outside\n", e->id);
    }
    step(s, "wait " + at(e));
}

Graph* begin_graph(Stream* s) {
    Guard guard(state().lock);
    s->capture = new Graph{++state().graphs, {}};
    state().captured_now.insert(s->capture);
    step(nullptr, "capture graph" + std::to_string(s->capture->id) + " on " + at(s));
    return s->capture;
}

Graph* end_graph(Stream* s) {
    Guard guard(state().lock);
    Graph* graph = s->capture;
    s->capture = nullptr;
    state().captured_now.erase(graph);
    for (Stream* other : state().in_graphs) if (other->capture == graph) other->capture = nullptr;
    if (graph) step(nullptr, "captured graph" + std::to_string(graph->id) + " steps "
                    + std::to_string(graph->steps.size()));
    return graph;
}

void run_graph(Stream* s, const Graph* graph) {
    Guard guard(state().lock);
    step(nullptr, "run graph" + std::to_string(graph->id) + " on " + at(s));
    for (const auto& each : graph->steps) {
        state().lines.push_back("> " + each.line);
        if (each.effect) each.effect();
    }
}

// What a copy brings to the GPU, so that two traces with the same line had the same bytes. Buffers have other addresses
// in each program, so of an address only the place in its buffer counts. Two smaller numbers may look like one now and
// then, so this is only for tables that have an address in at least one of 64 words. A tensor map has one in 16.
std::string digest(const void* from, size_t bytes) {
    std::vector<uint64_t> words(bytes / 8 + 1), places;
    std::memcpy(words.data(), from, bytes);
    size_t some = 0, addresses = 0;
    for (const uint64_t word : words) {
        uint64_t start = 0;
        size_t size;
        int number;
        // A registered buffer can be above bit 47 on a Linux ARM64 host. Let the buffer table decide.
        const bool is = word >> 40 && whole(reinterpret_cast<const void*>(word), &start, &size, &number);
        places.push_back(is ? word - start : word);
        some += word != 0;
        addresses += is;
    }
    // The mover's tables have slices, and those of ds41-fast only addresses. If all slices are equally long, this is said
    // once, and the rest is what a table of the addresses has.
    std::string each;
    const size_t count = bytes / 16;
    if (count > 1 && bytes % 16 == 0 && addresses == count && words[1] != 0) {
        bool alike = true;
        for (size_t i = 0; i < count; ++i) alike = alike && words[2 * i] >> 40 && words[2 * i + 1] == words[1];
        if (alike) {
            for (size_t i = 0; i < count; ++i) places[i] = places[2 * i];
            places.resize(count);
            places.push_back(0);
            each = " each " + std::to_string(words[1]);
        }
    }
    uint64_t sum = 14695981039346656037u;
    for (const uint64_t word : 64 * addresses > some ? places : words) {
        sum = (sum ^ word) * 1099511628211u;
        sum ^= sum >> 29;
    }
    char text[20];
    std::snprintf(text, sizeof text, " = %08x", static_cast<uint32_t>(sum ^ sum >> 32));
    return text + each;
}

void copy_too(bool (*wanted)(size_t bytes)) { also_copied = wanted; }

// The same for a copy to this place. The numbers of pages are said themselves, so that `compare.py` knows what the GPU
// has in its tables, however many pieces they are sent in.
std::string digest(const void* to, const void* from, size_t bytes) {
    uint64_t start = 0;
    size_t size;
    int number;
    if (bytes % 4 != 0 || !whole(to, &start, &size, &number)) return digest(from, bytes);
    {
        Guard guard(state().lock);
        const auto named = state().names.find(start);
        if (named == state().names.end() || named->second != "d_page_tables") return digest(from, bytes);
    }
    std::vector<int32_t> pages(bytes / 4);
    std::memcpy(pages.data(), from, bytes);
    std::string text = " = pages";
    for (size_t i = 0, end; i < pages.size(); i = end) {
        for (end = i + 1; end < pages.size() && pages[end] == pages[end - 1] + 1;) ++end;
        text += " " + std::to_string(pages[i]) + (end - i > 1 ? "*" + std::to_string(end - i) : "");
    }
    return text;
}

// TRACE_SPOIL=BYTES:N,N...: a bit is another one in the middle of what the Nth copies into a buffer of so many bytes
// read, and as before when they end. So this rank says there that it has another number than the others. A copy in a
// graph counts each time that it runs.
bool spoils(const void* to) {
    static const std::vector<uint64_t> wanted = [] {
        std::vector<uint64_t> all;
        const char* it = std::getenv("TRACE_SPOIL");
        while (it && *it) {
            char* end;
            all.push_back(std::strtoull(it, &end, 10));
            it = *end ? end + 1 : end;
        }
        return all;
    }();
    uint64_t start;
    size_t size;
    int number;
    if (wanted.empty() || !whole(to, &start, &size, &number) || size != wanted[0]) return false;
    static uint64_t count = 0;
    return std::find(wanted.begin() + 1, wanted.end(), ++count) != wanted.end();
}

// A pack of `fake_pack.py` has numbers in few places, and memory that nobody has written to is zero. So for a big copy
// to a new buffer it is enough to copy the pieces that aren't.
void copy_numbers(void* to, const void* from, size_t bytes) {
    static const std::vector<uint8_t> zeros(4096);
    for (size_t at = 0; at < bytes; at += zeros.size()) {
        const size_t count = std::min(zeros.size(), bytes - at);
        const uint8_t* const piece = static_cast<const uint8_t*>(from) + at;
        if (std::memcmp(piece, zeros.data(), count) != 0) std::memcpy(static_cast<uint8_t*>(to) + at, piece, count);
    }
}

void copy(Stream* s, const char* how, void* to, const void* from, size_t bytes, bool waits) {
    // Memory that isn't a buffer is copied now, since it may be gone when a graph runs.
    std::vector<uint8_t> now;
    if (!known(from) && really_copied(bytes)) now.assign(static_cast<const uint8_t*>(from),
                                                         static_cast<const uint8_t*>(from) + bytes);
    size_t left = 0;
    if ((known(to, &left) && left < bytes) || (known(from, &left) && left < bytes)) {
        std::fprintf(stderr, "trace: a copy of %zu bytes passes the end of a buffer\n", bytes);
        std::abort();
    }
    if (*how == 'h' && bytes > (8u << 20)) weights_come();
    if (!has_memory(reinterpret_cast<uint64_t>(to), bytes) || !has_memory(reinterpret_cast<uint64_t>(from), bytes)) {
        std::fprintf(stderr, "trace: a copy of %zu bytes uses addresses that have no memory\n", bytes);
        std::abort();
    }
    step(s, std::string(waits ? "copy " : "copy-async ") + how + " " + at(to) + " <- " + at(from) + " "
         + std::to_string(bytes) + (*how == 'h' && bytes <= kReallyCopied ? digest(to, from, bytes) : ""),
         [=, now = std::move(now)] {
             uint8_t* spoilt = nullptr;
             if (known(from) && spoils(to)) spoilt = static_cast<uint8_t*>(const_cast<void*>(from)) + bytes / 2;
             if (spoilt) *spoilt ^= 1;
             if (!really_copied(bytes)) {
                 // The host must not see old bytes, so what it could read becomes zeros.
                 if (!known(to)) std::memset(to, 0, bytes);
                 else if (*how == 'h' && alone && alone()) copy_numbers(to, from, bytes);
                 return;
             }
             std::memmove(to, now.empty() ? from : now.data(), bytes);
             if (spoilt) *spoilt ^= 1;
         });
}

void fill(Stream* s, void* to, int value, size_t bytes, size_t unit, bool waits) {
    size_t left = 0;
    if (known(to, &left) && left < bytes) {
        std::fprintf(stderr, "trace: a fill of %zu bytes passes the end of a buffer\n", bytes);
        std::abort();
    }
    if (!has_memory(reinterpret_cast<uint64_t>(to), bytes)) {
        std::fprintf(stderr, "trace: a fill of %zu bytes uses addresses that have no memory\n", bytes);
        std::abort();
    }
    step(s, std::string(waits ? "fill " : "fill-async ") + at(to) + " " + std::to_string(value) + " "
         + std::to_string(bytes) +
                (unit == 1 ? "" : " unit " + std::to_string(unit)),
         [=] {
             if (really_copied(bytes) && unit == 1) { std::memset(to, value, bytes); return; }
             if (value != 0) return;
             const uint64_t start = (reinterpret_cast<uint64_t>(to) + page() - 1) / page() * page();
             const uint64_t end = (reinterpret_cast<uint64_t>(to) + bytes) / page() * page();
             std::memset(to, 0, start - reinterpret_cast<uint64_t>(to));
             if (end > start) madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
             if (end >= start) std::memset(reinterpret_cast<void*>(end), 0, reinterpret_cast<uint64_t>(to)
                                           + bytes - end);
         });
}

// The compiler leaves gaps in structs as they are, and what is in them differs from run to run. These end in one.
struct Gap { const char* kernel; size_t size, used; };
constexpr Gap kGaps[] = {
    {"dspark_moe_w2_", 40, 36},                        // DsparkW2DirectMrSink
    {"rt_moe_decode_w2_lpt_", 48, 44},                 // LptDirectMrSink
    {"rt_prefill_bf16_64x128_k64_opt_", 48, 44},       // FfnNormP43b
    {"rt_linear_mxfp8_", 40, 37},                      // WormholeEpilogueSink, here and below
    {"z2b_mxfp8_decode_", 40, 37},
};

size_t used(const std::string& kernel, size_t size) {
    for (const Gap& gap : kGaps) {
        if (gap.size == size && kernel.compare(0, std::strlen(gap.kernel), gap.kernel) == 0) return gap.used;
    }
    return size;
}

void launch(Stream* s, const Launch& l) {
    Guard guard(state().lock);
    const auto three = [](const unsigned (&v)[3]) {
        std::string text = std::to_string(v[0]);
        if (v[1] != 1 || v[2] != 1) text += "x" + std::to_string(v[1]);
        if (v[2] != 1) text += "x" + std::to_string(v[2]);
        return text;
    };
    std::string line = "launch " + l.kernel->name + " grid " + three(l.grid) + " block " + three(l.block);
    if (l.shared) line += " shared " + std::to_string(l.shared);
    if (l.overlaps) line += " overlaps";
    if (l.signals) { line += " signals " + at(l.signals); l.signals->in = s->capture; }
    line += " (";
    std::vector<std::vector<uint8_t>> values;
    if (!l.kernel->known) line += "?";
    for (size_t i = 0; i < l.kernel->sizes.size(); ++i) {
        const auto* given = static_cast<const uint8_t*>(l.arguments[i]);
        const size_t size = l.kernel->sizes[i];
        std::vector<uint8_t> value(given, given + size);
        std::fill(value.begin() + static_cast<std::ptrdiff_t>(used(l.kernel->name, size)), value.end(), 0);
        values.push_back(std::move(value));
        const uint8_t* bytes = values.back().data();
        if (i) line += ", ";
        if (size > 8) line += "{";
        for (size_t offset = 0; offset < size;) {
            if (offset) line += " ";
            uint64_t eight = 0;
            if (offset % 8 == 0 && size - offset >= 8) std::memcpy(&eight, bytes + offset, 8);
            if (eight >= kPage && find(eight)) { line += at(eight); offset += 8; continue; }
            if (size == 8) {
                line += eight == 0 ? "0" : eight < (1ull << 40) ? std::to_string(eight) : "0x" + hex(eight);
                offset += 8;
                continue;
            }
            // A struct may hold an address of the host's. A page that is there tells it from two small numbers.
            if (offset % 8 == 0 && eight >> 40 && eight < (1ull << 48) &&
                msync(reinterpret_cast<void*>(eight / page() * page()), 1, MS_ASYNC) == 0) {
                line += "host";
                offset += 8;
                continue;
            }
            uint32_t four = 0;
            const size_t part = std::min<size_t>(4, size - offset);
            std::memcpy(&four, bytes + offset, part);
            const auto whole = static_cast<int32_t>(four);
            line += whole > -(1 << 24) && whole < (1 << 24) ? std::to_string(whole) : "0x" + hex(four);
            offset += part;
        }
        if (size > 8) line += "}";
    }
    line += ")";
    if (ran) {
        if (auto run = ran(l)) { step(s, line, std::move(run)); return; }
    }
    const auto result = state().results.find(l.kernel->name.substr(0, l.kernel->name.find('<')));
    if (result == state().results.end()) { step(s, line); return; }
    step(s, line, [run = result->second, values = std::move(values)] { run(values); });
}

void result_of(const std::string& name, Result result) {
    Guard guard(state().lock);
    state().results[name] = std::move(result);
}

void read_ptx(const char* text, size_t length) {
    // A kernel is `.entry NAME (` and then `.param [.align N] .TYPE NAME[SIZE]` until `)`.
    Guard guard(state().lock);
    const std::string_view all(text, length);
    for (size_t at = 0; (at = all.find(".entry", at)) != std::string_view::npos;) {
        size_t i = all.find_first_not_of(" \t\n", at + 6);
        const size_t name_end = all.find_first_of("( \t\n{", i);
        if (name_end == std::string_view::npos) return;
        const std::string symbol(all.substr(i, name_end - i));
        Kernel k{short_name(symbol), symbol, {}, true};
        const size_t next = all.find_first_of("({", name_end);
        at = name_end;
        if (next != std::string_view::npos && all[next] == '(') {
            const size_t end = all.find(')', next);
            std::string_view list = all.substr(next + 1, end - next - 1);
            for (size_t p = 0; (p = list.find(".param", p)) != std::string_view::npos;) {
                const size_t stop = std::min(list.find(".param", p + 6), list.size());
                const std::string_view one = list.substr(p + 6, stop - p - 6);
                size_t size = 0;
                if (const size_t open = one.find('['); open != std::string_view::npos) {
                    size = std::strtoull(std::string(one.substr(open + 1)).c_str(), nullptr, 10);
                } else {
                    for (const char* type : {"64", "32", "16", "8"}) {
                        for (const char* letter : {".u", ".s", ".b", ".f"}) {
                            const std::string whole = std::string(letter) + type + " ";
                            if (size == 0 && one.find(whole) != std::string_view::npos) size = std::strtoull(type,
                                nullptr, 10) / 8;
                        }
                    }
                }
                k.sizes.push_back(size);
                p = stop;
            }
            at = end;
        }
        const size_t code_end = std::min(all.find("\n}", at), all.size());
        k.waits = all.substr(at, code_end - at).find("griddepcontrol.wait") != std::string_view::npos;
        state().kernels[symbol] = k;
    }
    if (read_code) read_code(text, length);
}

bool read_cubin(const char* image) {
    // An ELF file. For each kernel it has a section `.nv.info.NAME` with entries: a byte for how the value is written,
    // one for what it is, and two for its size, which are the value itself unless the first byte is 4. The sizes of the
    // arguments are in those of kind 0x17: the index, the number, the offset, and in the upper 14 bits the size.
    const auto get = [&](auto kind, size_t at) {
        std::memcpy(&kind, image + at, sizeof kind);
        return kind;
    };
    if (std::memcmp(image, "\x7f" "ELF\2\1", 6) != 0 || get(uint16_t{}, 18) != 190) return false;
    const auto header = [&](size_t which) { return get(uint64_t{}, 40) + which * get(uint16_t{}, 58); };
    const uint64_t names = get(uint64_t{}, header(get(uint16_t{}, 62)) + 24);
    Guard guard(state().lock);
    for (size_t which = 0; which < get(uint16_t{}, 60); ++which) {
        const char* const name = image + names + get(uint32_t{}, header(which));
        if (std::strncmp(name, ".nv.info.", 9) != 0) continue;
        Kernel k{short_name(name + 9), name + 9, {}, true};
        size_t at = get(uint64_t{}, header(which) + 24);
        for (const size_t end = at + get(uint64_t{}, header(which) + 32); at < end;) {
            const bool is_apart = image[at] == 4;
            if (is_apart && image[at + 1] == 0x17) {
                const size_t number = get(uint16_t{}, at + 8);
                if (k.sizes.size() <= number) k.sizes.resize(number + 1);
                k.sizes[number] = get(uint32_t{}, at + 12) >> 18;
            }
            at += 4 + (is_apart ? get(uint16_t{}, at + 2) : 0);
        }
        state().kernels[k.symbol] = k;
    }
    return true;
}

std::vector<std::pair<uint64_t, size_t>> buffers() {
    Guard guard(state().lock);
    std::vector<std::pair<uint64_t, size_t>> all;
    for (const auto& [start, buffer] : state().buffers) if (buffer.live) all.emplace_back(start, buffer.bytes);
    return all;
}

const Kernel* kernel(const std::string& symbol) {
    Guard guard(state().lock);
    auto it = state().kernels.find(symbol);
    if (it == state().kernels.end()) it = state().kernels.emplace(symbol, Kernel{short_name(symbol), symbol, {}, false}).first;
    return &it->second;
}

bool fails(const char* call) {
    Guard guard(state().lock);
    const bool next = state().fail_next == call;
    if (next) state().fail_next.clear();
    if ((++state().calls[call] != state().fail_at || state().fail_call != call) && !next) return false;
    step(nullptr, std::string("FAILED ") + call);
    return true;
}

}  // namespace trace

using namespace trace;

extern "C" {

void trace_phase(const char* name) {
    if (told) told("phase", nullptr, nullptr, 0);
    step(nullptr, std::string("== ") + name);
}
void trace_fail_next(const char* call) {
    Guard guard(state().lock);
    state().fail_next = call;
}
void trace_line(void* s, const char* line) { step(s ? stream(s) : nullptr, line); }

void trace_call(void* s, const char* name, const void* const* addresses, const uint64_t* numbers, int count) {
    // An address where there is one, and else a number.
    std::string line = std::string(name) + " (";
    for (int i = 0; i < count; ++i) {
        if (i) line += ", ";
        line += addresses[i] ? at(addresses[i]) : std::to_string(numbers[i]);
    }
    std::function<void()> effect;
    if (told) effect = told(name, addresses, numbers, count);
    step(s ? stream(s) : nullptr, line + ")", std::move(effect));
}

void trace_name(const void* address, const char* name) {
    Guard guard(state().lock);
    if (known(address)) state().names.emplace(reinterpret_cast<uint64_t>(address), name);
}
void trace_name_stream(const void* s, const char* name) {
    Guard guard(state().lock);
    if (s) state().stream_names.emplace(s, name);
}
void trace_name_event(const void* e, const char* name) {
    Guard guard(state().lock);
    if (e) state().event_names.emplace(e, name);
}

void trace_write(const char* path) {
    Guard guard(state().lock);
    state().stream_names.emplace(&state().base, "default");
    FILE* file = std::fopen(path, "w");
    if (!file) { std::perror(path); std::exit(1); }
    for (const std::string& line : state().lines) std::fprintf(file, "%s\n", resolved(line).c_str());
    std::fclose(file);
    // How often each call that may fail was made, for `failures.py`.
    if (!(file = std::fopen((std::string(path) + ".calls").c_str(), "w"))) { std::perror(path); std::exit(1); }
    for (const auto& [name, count] : state().calls) std::fprintf(file, "%s %ld\n", name.c_str(), count);
    std::fclose(file);
}

}
