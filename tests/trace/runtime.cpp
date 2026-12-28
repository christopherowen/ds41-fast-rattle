// The part of the CUDA runtime that ds41-fast calls, for tests/trace.
#include "recorder.hpp"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

using namespace trace;

namespace {

thread_local cudaError_t last = cudaSuccess;
cudaError_t failed(cudaError_t error) { last = error; return error; }
#define MAY_FAIL(error) do { if (fails(__func__)) return failed(error); } while (0)

struct Handle { std::string symbol; };
std::map<const void*, Handle*>& handles() { static auto* all = new std::map<const void*, Handle*>; return *all; }
std::map<const void*, std::pair<std::string, void*>>& variables() {
    static auto* all = new std::map<const void*, std::pair<std::string, void*>>;
    return *all;
}
struct Call { dim3 grid, block; size_t shared; cudaStream_t stream; };
thread_local std::vector<Call> calls;

const char* way(cudaMemcpyKind kind) {
    switch (kind) {
        case cudaMemcpyHostToHost: return "h2h";
        case cudaMemcpyHostToDevice: return "h2d";
        case cudaMemcpyDeviceToHost: return "d2h";
        case cudaMemcpyDeviceToDevice: return "d2d";
        default: return "any";
    }
}

void read_params() {
    static std::once_flag once;
    std::call_once(once, [] {
        // The host object has no device code, so its PTX comes from a file.
        const char* paths = std::getenv("TRACE_PTX");
        if (!paths) return;
        std::string all(paths);
        for (size_t at = 0; at < all.size();) {
            const size_t end = std::min(all.find(':', at), all.size());
            FILE* file = std::fopen(all.substr(at, end - at).c_str(), "rb");
            if (!file) { std::perror(all.c_str()); std::exit(1); }
            std::string text;
            std::vector<char> part(1 << 20);
            for (size_t n; (n = std::fread(part.data(), 1, part.size(), file)) > 0;) text.append(part.data(), n);
            std::fclose(file);
            read_ptx(text.data(), text.size());
            at = end + 1;
        }
    });
}

cudaError_t start(const Handle* handle, dim3 grid, dim3 block, size_t shared, cudaStream_t on, void** arguments,
                  bool overlaps = false,
                  Event* signals = nullptr) {
    const Kernel* k = kernel(handle->symbol);
    launch(stream(on), {k, {grid.x, grid.y, grid.z}, {block.x, block.y, block.z}, shared, overlaps, signals,
                        arguments});
    return cudaSuccess;
}

}  // namespace

extern "C" {

// ---- what nvcc's stubs call

void** __cudaRegisterFatBinary(void*) { read_params(); static void* handle; return &handle; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char* host, char*, const char* name, int, void*, void*, void*, void*, int*) {
    handles()[host] = new Handle{name};
}
void __cudaRegisterVar(void**, char* host, char*, const char* name, int, size_t size, int, int) {
    variables()[host] = {name, reinterpret_cast<void*>(reserve(size))};
}
cudaError_t __cudaGetKernel(cudaKernel_t* out, const void* host) {
    const auto it = handles().find(host);
    if (it == handles().end()) return failed(cudaErrorInvalidDeviceFunction);
    *out = reinterpret_cast<cudaKernel_t>(it->second);
    return cudaSuccess;
}
unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shared, cudaStream_t on) {
    calls.push_back({grid, block, shared, on});
    return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, void* on) {
    const Call call = calls.back();
    calls.pop_back();
    *grid = call.grid; *block = call.block; *shared = call.shared; *static_cast<cudaStream_t*>(on) = call.stream;
    return cudaSuccess;
}
cudaError_t __cudaLaunchKernel(cudaKernel_t k, dim3 grid, dim3 block, void** arguments, size_t shared,
                               cudaStream_t on) {
    MAY_FAIL(cudaErrorLaunchFailure);
    return start(reinterpret_cast<const Handle*>(k), grid, block, shared, on, arguments);
}
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* host, void** arguments) {
    MAY_FAIL(cudaErrorLaunchFailure);
    bool overlaps = false;
    Event* signals = nullptr;
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        if (config->attrs[i].id == cudaLaunchAttributeProgrammaticStreamSerialization) {
            overlaps = config->attrs[i].val.programmaticStreamSerializationAllowed != 0;
        } else if (config->attrs[i].id == cudaLaunchAttributeProgrammaticEvent) {
            signals = reinterpret_cast<Event*>(config->attrs[i].val.programmaticEvent.event);
        } else {
            std::fprintf(stderr, "trace: launch attribute %d isn't recorded\n", static_cast<int>(config->attrs[i].id));
        }
    }
    // The stubs give the address of the host's function, and some callers a handle.
    const auto it = handles().find(host);
    const Handle* handle = it != handles().end() ? it->second : static_cast<const Handle*>(host);
    return start(handle, config->gridDim, config->blockDim, config->dynamicSmemBytes, config->stream, arguments,
                 overlaps, signals);
}

// ---- errors and the device

cudaError_t cudaGetLastError() { const cudaError_t e = last; last = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError() { return last; }
const char* cudaGetErrorString(cudaError_t e) {
    static thread_local char text[48];
    std::snprintf(text, sizeof text, "cuda error %d", static_cast<int>(e));
    return text;
}
cudaError_t cudaGetDevice(int* device) { *device = 0; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { MAY_FAIL(cudaErrorUnknown); step(nullptr, "finish device"); return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int) {
    switch (attribute) {
        case cudaDevAttrPageableMemoryAccess: *value = 1; break;
        case cudaDevAttrPageableMemoryAccessUsesHostPageTables: *value = 0; break;
        case cudaDevAttrMultiProcessorCount: *value = 48; break;
        case cudaDevAttrIntegrated: *value = 1; break;
        default:
            *value = 0;
            std::fprintf(stderr, "trace: device attribute %d is given as 0\n", static_cast<int>(attribute));
    }
    return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::memset(p, 0, sizeof *p);
    std::strcpy(p->name, "NVIDIA GB10");
    p->major = 12; p->minor = 1; p->multiProcessorCount = 48; p->integrated = 1;
    p->totalGlobalMem = 128ull << 30;
    return cudaSuccess;
}
cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value) {
    step(nullptr, "limit " + std::to_string(static_cast<int>(limit)) + " " + std::to_string(value));
    return cudaSuccess;
}
cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {
    *least = 0;
    *greatest = -5;
    return cudaSuccess;
}
cudaError_t cudaCtxResetPersistingL2Cache() { step(nullptr, "reset persisting L2"); return cudaSuccess; }
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, const void*) {
    std::memset(a, 0, sizeof *a);
    a->maxThreadsPerBlock = 1024;
    return cudaSuccess;
}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* blocks, const void*, int, size_t, unsigned) {
    *blocks = 4;
    return cudaSuccess;
}
cudaError_t cudaGetDriverEntryPointByVersion(const char* name, void** out, unsigned, unsigned long long,
                                             cudaDriverEntryPointQueryResult* result) {
    for (const char* version : {"_v2", ""}) {
        if ((*out = dlsym(RTLD_DEFAULT, (std::string(name) + version).c_str()))) {
            if (result) *result = cudaDriverEntryPointSuccess;
            return cudaSuccess;
        }
    }
    std::fprintf(stderr, "trace: no entry point %s\n", name);
    if (result) *result = cudaDriverEntryPointSymbolNotFound;
    return failed(cudaErrorInvalidValue);
}

// ---- memory

cudaError_t cudaMalloc(void** out, size_t bytes) {
    MAY_FAIL(cudaErrorMemoryAllocation);
    if (bytes == 0) { *out = nullptr; return cudaSuccess; }
    *out = allocate("device", bytes);
    return *out ? cudaSuccess : failed(cudaErrorMemoryAllocation);
}
cudaError_t cudaFree(void* address) {
    MAY_FAIL(cudaErrorInvalidValue);
    return !address || release("device", address) ? cudaSuccess : failed(cudaErrorInvalidValue);
}
cudaError_t cudaMallocAsync(void** out, size_t bytes, cudaStream_t) { return cudaMalloc(out, bytes); }
cudaError_t cudaFreeAsync(void* address, cudaStream_t) { return cudaFree(address); }
cudaError_t cudaHostAlloc(void** out, size_t bytes, unsigned flags) {
    MAY_FAIL(cudaErrorMemoryAllocation);
    *out = allocate("pinned", bytes, flags);
    return *out ? cudaSuccess : failed(cudaErrorMemoryAllocation);
}
cudaError_t cudaMallocHost(void** out, size_t bytes) { return cudaHostAlloc(out, bytes, 0); }
cudaError_t cudaFreeHost(void* address) {
    MAY_FAIL(cudaErrorInvalidValue);
    return !address || release("pinned", address) ? cudaSuccess : failed(cudaErrorInvalidValue);
}
cudaError_t cudaHostGetDevicePointer(void** out, void* address, unsigned) { *out = address; return cudaSuccess; }
cudaError_t cudaHostRegister(void* address, size_t bytes, unsigned) {
    step(nullptr, "register " + at(address) + " " + std::to_string(bytes));
    return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* address) { step(nullptr, "unregister " + at(address)); return cudaSuccess; }

cudaError_t cudaMemcpy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind) {
    MAY_FAIL(cudaErrorInvalidValue);
    if (bytes) copy(stream(nullptr), way(kind), to, from, bytes, true);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t on) {
    MAY_FAIL(cudaErrorInvalidValue);
    if (bytes) copy(stream(on), way(kind), to, from, bytes, false);
    return cudaSuccess;
}
cudaError_t cudaMemcpy2DAsync(void* to, size_t to_row, const void* from, size_t from_row, size_t width, size_t height,
                              cudaMemcpyKind kind, cudaStream_t on) {
    MAY_FAIL(cudaErrorInvalidValue);
    step(stream(on), std::string("copy-rows ") + way(kind) + " " + at(to) + " every " + std::to_string(to_row)
         + " <- " + at(from) +
                         " every " + std::to_string(from_row) + " " + std::to_string(width) + "x"
                             + std::to_string(height), [=] {
        for (size_t row = 0; row < height; ++row) {
            std::memmove(static_cast<char*>(to) + row * to_row, static_cast<const char*>(from) + row * from_row, width);
        }
    });
    return cudaSuccess;
}
cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* from, size_t bytes, size_t offset, cudaMemcpyKind) {
    const auto it = variables().find(symbol);
    if (it == variables().end()) return failed(cudaErrorInvalidSymbol);
    uint64_t value = 0;
    std::memcpy(&value, from, bytes < 8 ? bytes : 8);
    step(nullptr, "set variable " + kernel(it->second.first)->name + "+" + std::to_string(offset) + " "
         + std::to_string(bytes) + " " + at(value));
    return cudaSuccess;
}
cudaError_t cudaMemset(void* to, int value, size_t bytes) {
    MAY_FAIL(cudaErrorInvalidValue);
    if (bytes) fill(stream(nullptr), to, value, bytes, 1, true);
    return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* to, int value, size_t bytes, cudaStream_t on) {
    MAY_FAIL(cudaErrorInvalidValue);
    if (bytes) fill(stream(on), to, value, bytes, 1, false);
    return cudaSuccess;
}
cudaError_t cudaMemset2DAsync(void* to, size_t pitch, int value, size_t width, size_t height, cudaStream_t on) {
    for (size_t row = 0; row < height; ++row) cudaMemsetAsync(static_cast<char*>(to) + row * pitch, value, width, on);
    return cudaSuccess;
}

// ---- streams and events

cudaError_t cudaStreamCreateWithPriority(cudaStream_t* out, unsigned flags, int priority) {
    MAY_FAIL(cudaErrorMemoryAllocation);
    *out = reinterpret_cast<cudaStream_t>(new_stream(priority, flags));
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* out, unsigned flags) {
    return cudaStreamCreateWithPriority(out, flags, 0);
}
cudaError_t cudaStreamCreate(cudaStream_t* out) { return cudaStreamCreateWithPriority(out, 0, 0); }
cudaError_t cudaStreamDestroy(cudaStream_t s) { step(nullptr, "free " + at(stream(s))); return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    MAY_FAIL(cudaErrorUnknown);
    step(nullptr, "finish " + at(stream(s)));
    return cudaSuccess;
}
cudaError_t cudaStreamQuery(cudaStream_t s) {
    MAY_FAIL(cudaErrorUnknown);
    step(nullptr, "ask " + at(stream(s)));
    return cudaSuccess;
}
cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    MAY_FAIL(cudaErrorInvalidResourceHandle);
    trace::wait(stream(s), reinterpret_cast<Event*>(e));
    return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* out, unsigned flags) {
    MAY_FAIL(cudaErrorMemoryAllocation);
    *out = reinterpret_cast<cudaEvent_t>(new_event(flags));
    return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* out) { return cudaEventCreateWithFlags(out, 0); }
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    MAY_FAIL(cudaErrorInvalidResourceHandle);
    trace::record(stream(s), reinterpret_cast<Event*>(e));
    return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    MAY_FAIL(cudaErrorUnknown);
    step(nullptr, "finish " + at(reinterpret_cast<Event*>(e)));
    return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t e) {
    MAY_FAIL(cudaErrorUnknown);
    step(nullptr, "ask " + at(reinterpret_cast<Event*>(e)));
    return cudaSuccess;
}
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t from, cudaEvent_t to) {
    MAY_FAIL(cudaErrorInvalidResourceHandle);
    *ms = between(reinterpret_cast<Event*>(from), reinterpret_cast<Event*>(to));
    return cudaSuccess;
}

// ---- graphs

cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* status) {
    *status = stream(s)->capture ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
    MAY_FAIL(cudaErrorIllegalState);
    begin_graph(stream(s));
    return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* out) {
    MAY_FAIL(cudaErrorIllegalState);
    *out = reinterpret_cast<cudaGraph_t>(end_graph(stream(s)));
    return *out ? cudaSuccess : failed(cudaErrorIllegalState);
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* out, cudaGraph_t graph, unsigned long long flags) {
    MAY_FAIL(cudaErrorMemoryAllocation);
    step(nullptr, "ready graph" + std::to_string(reinterpret_cast<Graph*>(graph)->id) + " flags "
         + std::to_string(flags));
    *out = reinterpret_cast<cudaGraphExec_t>(new Graph(*reinterpret_cast<Graph*>(graph)));
    return cudaSuccess;
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t s) {
    MAY_FAIL(cudaErrorLaunchFailure);
    run_graph(stream(s), reinterpret_cast<const Graph*>(graph));
    return cudaSuccess;
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) { delete reinterpret_cast<Graph*>(graph); return cudaSuccess; }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graph) { delete reinterpret_cast<Graph*>(graph); return cudaSuccess; }

}
