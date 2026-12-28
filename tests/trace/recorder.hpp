// What the stand-ins for CUDA share: buffers that take no memory until someone touches them, streams, graphs and the
// list of what was asked for. Nothing runs on a GPU here, and no kernel does anything.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace trace {

// How big each argument of a kernel is, in order.
struct Kernel {
    std::string name;          // without namespace and parameters, with template arguments
    std::string symbol;
    std::vector<size_t> sizes;
    bool known = false;        // whether `sizes` was found
    bool waits = true;         // whether it ever waits for the kernel before, if its PTX was read
};

struct Graph {
    struct Step { std::string line; std::function<void()> effect; };
    int id = 0;
    std::vector<Step> steps;
};

struct Stream { int id = 0; int priority = 0; unsigned flags = 0; Graph* capture = nullptr; };
// `in`: the graph that it was recorded in, and `when`: the GPU's time then.
struct Event { int id = 0; unsigned flags = 0; Graph* in = nullptr; double when = 0; };

// Everything here happens under this lock.
using Guard = std::lock_guard<std::recursive_mutex>;
std::recursive_mutex& whole_lock();

// A line for the trace. `effect` is what the call does to memory that the host can see. If the stream is being
// captured, both go into the graph, and happen when it is launched.
void step(Stream* stream, const std::string& line, std::function<void()> effect = {});
// The same outside of streams. If that is what the last line says, it only says how often.
void step_again(const std::string& line);

// How an address is written in a line. The names are filled in at the end, when they are all known.
std::string at(const void* address);
std::string at(uint64_t address);
std::string at(const Stream* stream);
std::string at(const Event* event);

// Null if there is no space left. A `range` starts at a multiple of 2 MiB.
void* allocate(const char* kind, size_t bytes, unsigned flags = 0);
bool release(const char* kind, void* address);             // false if it isn't the start of a buffer of that kind
uint64_t reserve(size_t bytes, size_t multiple = 1);       // addresses without a line in the trace
bool known(const void* address, size_t* left = nullptr);   // whether it lies in a buffer, and how much follows
bool whole(const void* address, uint64_t* start, size_t* bytes, int* number);   // the buffer around it

Stream* stream(void* handle);                              // the default one for null; stops if it isn't a stream
Stream* new_stream(int priority, unsigned flags);
Event* new_event(unsigned flags);

void record(Stream* stream, Event* event);
// As with CUDA, a stream that waits for an event out of a graph becomes part of that graph until its capture ends.
void wait(Stream* stream, Event* event);
// The GPU takes no time for what isn't done here. A kernel for which that matters says how many ms have passed.
void pass_time(double ms);
float between(const Event* from, const Event* to);

Graph* begin_graph(Stream* stream);
Graph* end_graph(Stream* stream);                          // null if the stream wasn't captured
void run_graph(Stream* stream, const Graph* graph);

// `pages.hpp`: the first big copy brings the weights, and nothing may use addresses in a range that have no memory.
void weights_come();
bool has_memory(uint64_t address, uint64_t bytes);

// Copies and fills, as far as the host can notice them. Big ones only leave a line.
void copy(Stream* stream, const char* how, void* to, const void* from, size_t bytes, bool waits);
void fill(Stream* stream, void* to, int value, size_t bytes, size_t unit, bool waits);

struct Launch {
    const Kernel* kernel;
    unsigned grid[3], block[3];
    size_t shared;
    bool overlaps;       // whether it may start before the kernel in front of it has ended
    Event* signals;      // recorded as soon as all of its blocks allow the next kernel to start
    void* const* arguments;
};
void launch(Stream* stream, const Launch& launch);
// Sets what a kernel leaves behind, for the few whose results decide what the host does next.
using Result = std::function<void(const std::vector<std::vector<uint8_t>>& arguments)>;
void result_of(const std::string& kernel, Result result);
// Big copies are left out, since nearly all of them are weights. Those of a size for which `wanted` is true are done.
void copy_too(bool (*wanted)(size_t bytes));

// The sizes of every kernel's arguments in a module's PTX, by the kernel's symbol.
void read_ptx(const char* text, size_t length);
// The same for a module that ptxas has made. It says no if this is something else.
bool read_cubin(const char* image);
const Kernel* kernel(const std::string& symbol);

// Where the buffers are that are there now, and their sizes.
std::vector<std::pair<uint64_t, size_t>> buffers();
// `live.cpp` has these, for a stand-in whose kernels do something. `ran` gives what a launch does, or nothing if
// this kernel stays one that does nothing.
__attribute__((weak)) void read_code(const char* text, size_t length);
__attribute__((weak)) std::function<void()> ran(const Launch& launch);
// `sends.cpp`: what a kernel that doesn't run tells the ring's thread, or nothing if it sends nothing.
std::function<void()> sent(const Launch& launch);
// `sums.cpp`: what a call of the ring brings that is only told, or nothing. And whether these are wanted.
__attribute__((weak)) std::function<void()> told(const std::string& name, const void* const* addresses,
                                                 const uint64_t* numbers, int count);
__attribute__((weak)) bool alone();

// Whether this call is the one that shall fail: TRACE_FAIL=NAME:N lets the Nth call of NAME fail.
bool fails(const char* call);

}  // namespace trace

// For the programs that are traced. Both sides use them, so they have C names.
extern "C" {
void trace_phase(const char* name);
void trace_fail_next(const char* call);                   // the next call of this name fails, as with TRACE_FAIL
void trace_line(void* stream, const char* line);           // `{}` in it can't be used for addresses, see trace_call
void trace_call(void* stream, const char* name, const void* const* addresses, const uint64_t* numbers, int count);
void trace_name(const void* address, const char* name);
void trace_name_stream(const void* stream, const char* name);
void trace_name_event(const void* event, const char* name);
// Writes the trace, and how often each call was made to `path.calls`. For a program that doesn't call it, TRACE_OUT
// says the path.
void trace_write(const char* path);
}
