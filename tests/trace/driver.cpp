// The part of the CUDA driver that the mover and ds41-fast's KV pool call, for tests/trace.
#include "pages.hpp"

#include <cuda.h>

using namespace trace;

namespace {

#define MAY_FAIL(error) do { if (fails(__func__)) return error; } while (0)
int device = 0;
thread_local CUcontext current = nullptr;
CUcontext primary = reinterpret_cast<CUcontext>(&device);

void* host(CUdeviceptr address) { return reinterpret_cast<void*>(address); }

CUresult start(CUfunction f, const unsigned (&grid)[3], const unsigned (&block)[3], unsigned shared, CUstream on,
               void** arguments, bool overlaps = false, Event* signals = nullptr) {
    const auto* k = reinterpret_cast<const Kernel*>(f);
    // A kernel that may start before the one before it has ended has to wait for that before it reads what that writes.
    // `prefetch_early` reads nothing: it asks the cache for weights.
    if (overlaps && !k->waits && k->symbol != "prefetch_early") {
        std::fprintf(stderr, "trace: %s may start early, and never waits for the kernel before\n", k->symbol.c_str());
        std::_Exit(3);
    }
    launch(stream(on), {k, {grid[0], grid[1], grid[2]}, {block[0], block[1], block[2]}, shared, overlaps, signals,
                        arguments});
    return CUDA_SUCCESS;
}

}  // namespace

extern "C" {

// ---- the device and its context

CUresult cuInit(unsigned) { MAY_FAIL(CUDA_ERROR_NO_DEVICE); return CUDA_SUCCESS; }
CUresult cuDriverGetVersion(int* version) { *version = CUDA_VERSION; return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice* out, int) { *out = 0; return CUDA_SUCCESS; }
CUresult cuDeviceGetCount(int* count) { *count = 1; return CUDA_SUCCESS; }
CUresult cuDeviceGetName(char* name, int length, CUdevice) {
    std::snprintf(name, length, "NVIDIA GB10");
    return CUDA_SUCCESS;
}
CUresult cuDeviceTotalMem_v2(size_t* bytes, CUdevice) { *bytes = 128ull << 30; return CUDA_SUCCESS; }
CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice) {
    switch (attribute) {
        case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:
        case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS:
        case CU_DEVICE_ATTRIBUTE_INTEGRATED: *value = 1; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *value = 12; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *value = 1; break;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = 48; break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *value = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *value = 64; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *value = 2147483647; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *value = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *value = 232448; break;
        default: *value = 0;
    }
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext* out, CUdevice) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    *out = primary;
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice) { return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice, unsigned) { return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxGetState(CUdevice, unsigned* flags, int* active) {
    *flags = 0;
    *active = 1;
    return CUDA_SUCCESS;
}
CUresult cuCtxGetCurrent(CUcontext* out) { *out = current; return CUDA_SUCCESS; }
CUresult cuCtxSetCurrent(CUcontext context) { current = context; return CUDA_SUCCESS; }
CUresult cuCtxSetFlags(unsigned) { return CUDA_SUCCESS; }
CUresult cuCtxGetDevice(CUdevice* out) { *out = 0; return CUDA_SUCCESS; }
// The same number as `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` in `runtime.cpp`, and as made up.
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, CUfunction, int, size_t) {
    *blocks = 4;
    return CUDA_SUCCESS;
}
CUresult cuCtxGetApiVersion(CUcontext, unsigned* version) { *version = CUDA_VERSION; return CUDA_SUCCESS; }
CUresult cuCtxGetLimit(size_t* value, CUlimit) { *value = 0; return CUDA_SUCCESS; }
CUresult cuCtxSetLimit(CUlimit limit, size_t value) {
    step(nullptr, "limit " + std::to_string(static_cast<int>(limit)) + " " + std::to_string(value));
    return CUDA_SUCCESS;
}
CUresult cuCtxGetStreamPriorityRange(int* least, int* greatest) { *least = 0; *greatest = -5; return CUDA_SUCCESS; }
CUresult cuCtxSynchronize() { MAY_FAIL(CUDA_ERROR_UNKNOWN); step(nullptr, "finish device"); return CUDA_SUCCESS; }
CUresult cuCtxResetPersistingL2Cache() { step(nullptr, "reset persisting L2"); return CUDA_SUCCESS; }
CUresult cuGetErrorName(CUresult error, const char** out) {
    static thread_local char text[48];
    std::snprintf(text, sizeof text, "CUDA_ERROR_%d", static_cast<int>(error));
    *out = text;
    return CUDA_SUCCESS;
}
CUresult cuGetErrorString(CUresult error, const char** out) { return cuGetErrorName(error, out); }

// ---- modules and launches

CUresult cuModuleLoadDataEx(CUmodule* out, const void* image, unsigned, CUjit_option*, void**) {
    MAY_FAIL(CUDA_ERROR_INVALID_IMAGE);
    // PTX is text that ends in a zero.
    const char* text = static_cast<const char*>(image);
    if (!read_cubin(text)) {
        if (!std::strstr(text, ".entry")) {
            std::fprintf(stderr, "trace: a module is neither PTX nor a cubin\n");
            return CUDA_ERROR_INVALID_IMAGE;
        }
        read_ptx(text, std::strlen(text));
    }
    *out = reinterpret_cast<CUmodule>(new int);
    return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule* out, const void* image) {
    return cuModuleLoadDataEx(out, image, 0, nullptr, nullptr);
}
CUresult cuModuleUnload(CUmodule module) { delete reinterpret_cast<int*>(module); return CUDA_SUCCESS; }
CUresult cuModuleGetFunction(CUfunction* out, CUmodule, const char* name) {
    MAY_FAIL(CUDA_ERROR_NOT_FOUND);
    const Kernel* k = kernel(name);
    if (!k->known) return CUDA_ERROR_NOT_FOUND;
    *out = reinterpret_cast<CUfunction>(const_cast<Kernel*>(k));
    return CUDA_SUCCESS;
}
CUresult cuModuleGetGlobal_v2(CUdeviceptr* address, size_t* bytes, CUmodule, const char* name) {
    static std::map<std::string, uint64_t> all;
    const Guard guard(whole_lock());
    uint64_t& place = all[name];
    if (!place) place = reserve(1u << 16);
    if (address) *address = place;
    if (bytes) *bytes = 1u << 16;
    return CUDA_SUCCESS;
}
CUresult cuFuncGetAttribute(int* value, CUfunction_attribute attribute, CUfunction) {
    *value = attribute == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ? 1024 : 0;
    return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int) { return CUDA_SUCCESS; }
CUresult cuFuncSetCacheConfig(CUfunction, CUfunc_cache) { return CUDA_SUCCESS; }
CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned shared, CUstream on, void** arguments, void**) {
    MAY_FAIL(CUDA_ERROR_LAUNCH_FAILED);
    return start(f, {gx, gy, gz}, {bx, by, bz}, shared, on, arguments);
}
CUresult cuLaunchKernelEx(const CUlaunchConfig* c, CUfunction f, void** arguments, void**) {
    MAY_FAIL(CUDA_ERROR_LAUNCH_FAILED);
    bool overlaps = false;
    Event* signals = nullptr;
    for (unsigned i = 0; i < c->numAttrs; ++i) {
        if (c->attrs[i].id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
            overlaps = c->attrs[i].value.programmaticStreamSerializationAllowed != 0;
        } else if (c->attrs[i].id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT) {
            signals = reinterpret_cast<Event*>(c->attrs[i].value.programmaticEvent.event);
        } else {
            std::fprintf(stderr, "trace: launch attribute %d isn't recorded\n", static_cast<int>(c->attrs[i].id));
        }
    }
    return start(f, {c->gridDimX, c->gridDimY, c->gridDimZ}, {c->blockDimX, c->blockDimY, c->blockDimZ},
                 c->sharedMemBytes, c->hStream, arguments, overlaps, signals);
}
CUresult cuLaunchHostFunc(CUstream s, CUhostFn f, void* data) {
    MAY_FAIL(CUDA_ERROR_UNKNOWN);
    step(stream(s), "call host", [=] { f(data); });
    return CUDA_SUCCESS;
}

// ---- memory

CUresult cuMemAlloc_v2(CUdeviceptr* out, size_t bytes) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    if (bytes == 0) return CUDA_ERROR_INVALID_VALUE;
    *out = reinterpret_cast<CUdeviceptr>(allocate("device", bytes));
    return *out ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemFree_v2(CUdeviceptr address) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    return !address || release("device", host(address)) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult cuMemHostAlloc(void** out, size_t bytes, unsigned flags) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    *out = allocate("pinned", bytes, flags);
    return *out ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemAllocHost_v2(void** out, size_t bytes) { return cuMemHostAlloc(out, bytes, 0); }
CUresult cuMemFreeHost(void* address) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    return !address || release("pinned", address) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* out, void* address, unsigned) {
    *out = reinterpret_cast<CUdeviceptr>(address);
    return CUDA_SUCCESS;
}
CUresult cuMemGetInfo_v2(size_t* available, size_t* total) {
    *available = 100ull << 30;
    *total = 128ull << 30;
    return CUDA_SUCCESS;
}

#define COPY(name, to_type, from_type, how) \
    CUresult name##_v2(to_type to, from_type from, size_t bytes) { \
        MAY_FAIL(CUDA_ERROR_INVALID_VALUE); \
        if (bytes) copy(stream(nullptr), how, (void*)to, (const void*)from, bytes, true); \
        return CUDA_SUCCESS; \
    }
#define COPY_ASYNC(name, to_type, from_type, how) \
    CUresult name##Async_v2(to_type to, from_type from, size_t bytes, CUstream on) { \
        MAY_FAIL(CUDA_ERROR_INVALID_VALUE); \
        if (bytes) copy(stream(on), how, (void*)to, (const void*)from, bytes, false); \
        return CUDA_SUCCESS; \
    }
COPY(cuMemcpyHtoD, CUdeviceptr, const void*, "h2d")
COPY(cuMemcpyDtoH, void*, CUdeviceptr, "d2h")
COPY(cuMemcpyDtoD, CUdeviceptr, CUdeviceptr, "d2d")
COPY_ASYNC(cuMemcpyHtoD, CUdeviceptr, const void*, "h2d")
COPY_ASYNC(cuMemcpyDtoH, void*, CUdeviceptr, "d2h")
COPY_ASYNC(cuMemcpyDtoD, CUdeviceptr, CUdeviceptr, "d2d")
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* c, CUstream on) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    const auto place = [](CUmemorytype type, const void* h, CUdeviceptr d) {
        return type == CU_MEMORYTYPE_HOST ? const_cast<void*>(h) : host(d);
    };
    char* to = static_cast<char*>(place(c->dstMemoryType, c->dstHost, c->dstDevice)) + c->dstY * c->dstPitch
        + c->dstXInBytes;
    const char* from = static_cast<char*>(place(c->srcMemoryType, c->srcHost, c->srcDevice)) + c->srcY * c->srcPitch
        + c->srcXInBytes;
    const char* how = c->srcMemoryType == CU_MEMORYTYPE_HOST ? "h2d" : c->dstMemoryType == CU_MEMORYTYPE_HOST
        ? "d2h" : "d2d";
    const size_t to_row = c->dstPitch, from_row = c->srcPitch, width = c->WidthInBytes, height = c->Height;
    step(stream(on), std::string("copy-rows ") + how + " " + at(to) + " every " + std::to_string(to_row) + " <- "
         + at(from) +
                         " every " + std::to_string(from_row) + " " + std::to_string(width) + "x"
                             + std::to_string(height), [=] {
        for (size_t row = 0; row < height; ++row) std::memmove(to + row * to_row, from + row * from_row, width);
    });
    return CUDA_SUCCESS;
}
CUresult cuMemGetAddressRange_v2(CUdeviceptr* start, size_t* bytes, CUdeviceptr address) {
    uint64_t first = 0;
    size_t all = 0;
    int number = 0;
    if (!whole(reinterpret_cast<const void*>(address), &first, &all, &number)) return CUDA_ERROR_NOT_FOUND;
    if (start) *start = first;
    if (bytes) *bytes = all;
    return CUDA_SUCCESS;
}
CUresult cuPointerGetAttribute(void* out, CUpointer_attribute which, CUdeviceptr address) {
    uint64_t first = 0;
    size_t all = 0;
    int number = 0;
    if (!whole(reinterpret_cast<const void*>(address), &first, &all, &number)) return CUDA_ERROR_INVALID_VALUE;
    if (which != CU_POINTER_ATTRIBUTE_BUFFER_ID) {
        std::fprintf(stderr, "trace: attribute %d of an address isn't there\n", static_cast<int>(which));
        return CUDA_ERROR_INVALID_VALUE;
    }
    *static_cast<unsigned long long*>(out) = static_cast<unsigned long long>(number);
    return CUDA_SUCCESS;
}
CUresult cuMemsetD8_v2(CUdeviceptr to, unsigned char value, size_t bytes) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    if (bytes) fill(stream(nullptr), host(to), value, bytes, 1, true);
    return CUDA_SUCCESS;
}
CUresult cuMemsetD8Async(CUdeviceptr to, unsigned char value, size_t bytes, CUstream on) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    if (bytes) fill(stream(on), host(to), value, bytes, 1, false);
    return CUDA_SUCCESS;
}

// ---- memory whose addresses and pages are asked for apart

CUresult cuMemGetAllocationGranularity(size_t* bytes, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) {
    *bytes = kGranule;
    return CUDA_SUCCESS;
}
CUresult cuMemAddressReserve(CUdeviceptr* out, size_t bytes, size_t, CUdeviceptr, unsigned long long) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    const Guard guard(whole_lock());
    if (bytes == 0 || bytes % kGranule) return CUDA_ERROR_INVALID_VALUE;
    *out = reinterpret_cast<CUdeviceptr>(allocate("range", bytes));
    if (!*out) return CUDA_ERROR_OUT_OF_MEMORY;
    memory().ranges[*out] = bytes;
    return CUDA_SUCCESS;
}
CUresult cuMemAddressFree(CUdeviceptr address, size_t bytes) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    const Guard guard(whole_lock());
    auto& [ranges, places, pieces, handle, back, page, is_before, taken] = memory();
    const auto range = ranges.find(address);
    const auto place = places.lower_bound(address);
    if (range == ranges.end() || range->second != bytes || (place != places.end() && place->first < address + bytes)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    ranges.erase(range);
    return release("range", host(address)) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult cuMemCreate(CUmemGenericAllocationHandle* out, size_t bytes, const CUmemAllocationProp*, unsigned long long) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    const Guard guard(whole_lock());
    if (bytes == 0 || bytes % kGranule) return CUDA_ERROR_INVALID_VALUE;
    *out = take_piece(bytes);
    if (memory().is_before) { tell_free(); step_again("take " + std::to_string(bytes)); }
    return CUDA_SUCCESS;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    const Guard guard(whole_lock());
    auto& all = memory();
    const auto piece = all.pieces.find(handle);
    if (piece == all.pieces.end() || piece->second.is_released) return CUDA_ERROR_INVALID_VALUE;
    const size_t bytes = piece->second.bytes;
    piece->second.is_released = true;
    end_piece(handle);
    if (all.is_before) { tell_free(); step_again("give back " + std::to_string(bytes)); }
    return CUDA_SUCCESS;
}
CUresult cuMemMap(CUdeviceptr address, size_t bytes, size_t offset, CUmemGenericAllocationHandle handle,
                  unsigned long long) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    const Guard guard(whole_lock());
    auto& all = memory();
    const auto piece = all.pieces.find(handle);
    const auto range = all.ranges.upper_bound(address);
    if (piece == all.pieces.end() || piece->second.is_released || range == all.ranges.begin() || address % kGranule
        || bytes == 0 || bytes % kGranule || offset + bytes > piece->second.bytes) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    // CUDA allows that, and then two buffers are one.
    if (piece->second.is_mapped || piece->second.bytes != bytes) {
        std::fprintf(stderr, "trace: a piece of memory gets a second address, or only a part of it gets one\n");
        std::_Exit(3);
    }
    const auto [start, there] = *std::prev(range);
    const auto next = all.places.lower_bound(address);
    if (address + bytes > start + there || (next != all.places.end() && next->first < address + bytes)
        || (next != all.places.begin() && address < std::prev(next)->first + std::prev(next)->second.bytes)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    piece->second.is_mapped = true;
    all.places[address] = {bytes, handle, false};
    if (!all.is_before) step(nullptr, "map " + at(static_cast<uint64_t>(address)) + " " + std::to_string(bytes));
    return CUDA_SUCCESS;
}
CUresult cuMemSetAccess(CUdeviceptr address, size_t bytes, const CUmemAccessDesc*, size_t) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    const Guard guard(whole_lock());
    auto& all = memory();
    // Before the weights come there are tens of thousands of pieces, so all that get their access at once are one line,
    // whatever their order was. The number depends on which page of the memory is where.
    uint64_t end = address, count = 0, sum = 14695981039346656037u;
    for (auto it = all.places.find(address); end < address + bytes; ++it, ++count) {
        if (it == all.places.end() || it->first != end) return CUDA_ERROR_INVALID_VALUE;
        it->second.is_open = true;
        end += it->second.bytes;
        for (const uint32_t page : all.pieces.at(it->second.handle).pages) sum = (sum ^ page) * 1099511628211u;
        sum = (sum ^ it->second.bytes) * 1099511628211u;
    }
    if (end != address + bytes) return CUDA_ERROR_INVALID_VALUE;
    if (!all.is_before) return CUDA_SUCCESS;
    step(nullptr, "map " + at(static_cast<uint64_t>(address)) + " " + std::to_string(bytes) + " in "
         + std::to_string(count) + " pieces, pages " + std::to_string(sum % 1000000007));
    return CUDA_SUCCESS;
}
CUresult cuMemUnmap(CUdeviceptr address, size_t bytes) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    const Guard guard(whole_lock());
    auto& all = memory();
    const auto first = all.places.find(address);
    uint64_t end = address;
    auto last = first;
    for (; last != all.places.end() && last->first == end && end < address + bytes; ++last) end += last->second.bytes;
    if (bytes == 0 || end != address + bytes) return CUDA_ERROR_INVALID_VALUE;
    for (auto it = first; it != last; ++it) {
        all.pieces.at(it->second.handle).is_mapped = false;
        end_piece(it->second.handle);
    }
    all.places.erase(first, last);
    step(nullptr, "unmap " + at(static_cast<uint64_t>(address)) + " " + std::to_string(bytes));
    return CUDA_SUCCESS;
}

// ---- streams, events and graphs

// A descriptor for tiles in two dimensions. What a real one looks like is secret, so this one just says what was asked.
CUresult cuTensorMapEncodeTiled(CUtensorMap* out, CUtensorMapDataType type, cuuint32_t rank, void* address,
                                const cuuint64_t* size,
                                const cuuint64_t* stride, const cuuint32_t* box, const cuuint32_t* step,
                                    CUtensorMapInterleave,
                                CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion, CUtensorMapFloatOOBfill) {
    MAY_FAIL(CUDA_ERROR_INVALID_VALUE);
    std::memset(out, 0, sizeof *out);
    out->opaque[0] = reinterpret_cast<uint64_t>(address);
    out->opaque[1] = type | static_cast<uint64_t>(swizzle) << 16 | static_cast<uint64_t>(promotion) << 32;
    for (cuuint32_t i = 0; i < rank && i < 5; ++i) {
        out->opaque[2 + i] = size[i];
        out->opaque[7 + i] = i ? stride[i - 1] : 1;
    }
    for (cuuint32_t i = 0; i < rank && i < 2; ++i) out->opaque[12 + i] = box[i] | static_cast<uint64_t>(step
        ? step[i] : 1) << 32;
    return CUDA_SUCCESS;
}

CUresult cuStreamCreateWithPriority(CUstream* out, unsigned flags, int priority) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    *out = reinterpret_cast<CUstream>(new_stream(priority, flags));
    return CUDA_SUCCESS;
}
CUresult cuStreamCreate(CUstream* out, unsigned flags) { return cuStreamCreateWithPriority(out, flags, 0); }
CUresult cuStreamDestroy_v2(CUstream s) { step(nullptr, "free " + at(stream(s))); return CUDA_SUCCESS; }
CUresult cuStreamGetPriority(CUstream s, int* priority) { *priority = stream(s)->priority; return CUDA_SUCCESS; }
CUresult cuStreamSynchronize(CUstream s) {
    MAY_FAIL(CUDA_ERROR_UNKNOWN);
    step(nullptr, "finish " + at(stream(s)));
    return CUDA_SUCCESS;
}
CUresult cuStreamQuery(CUstream s) {
    MAY_FAIL(CUDA_ERROR_UNKNOWN);
    step(nullptr, "ask " + at(stream(s)));
    return CUDA_SUCCESS;
}
CUresult cuStreamWaitEvent(CUstream s, CUevent e, unsigned) {
    MAY_FAIL(CUDA_ERROR_INVALID_HANDLE);
    trace::wait(stream(s), reinterpret_cast<Event*>(e));
    return CUDA_SUCCESS;
}
CUresult cuEventCreate(CUevent* out, unsigned flags) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    *out = reinterpret_cast<CUevent>(new_event(flags));
    return CUDA_SUCCESS;
}
CUresult cuEventDestroy_v2(CUevent) { return CUDA_SUCCESS; }
CUresult cuEventRecord(CUevent e, CUstream s) {
    MAY_FAIL(CUDA_ERROR_INVALID_HANDLE);
    trace::record(stream(s), reinterpret_cast<Event*>(e));
    return CUDA_SUCCESS;
}
CUresult cuEventSynchronize(CUevent e) {
    MAY_FAIL(CUDA_ERROR_UNKNOWN);
    step(nullptr, "finish " + at(reinterpret_cast<Event*>(e)));
    return CUDA_SUCCESS;
}
CUresult cuEventQuery(CUevent e) {
    MAY_FAIL(CUDA_ERROR_UNKNOWN);
    step(nullptr, "ask " + at(reinterpret_cast<Event*>(e)));
    return CUDA_SUCCESS;
}
CUresult cuEventElapsedTime_v2(float* ms, CUevent from, CUevent to) {
    MAY_FAIL(CUDA_ERROR_INVALID_HANDLE);
    *ms = between(reinterpret_cast<Event*>(from), reinterpret_cast<Event*>(to));
    return CUDA_SUCCESS;
}

CUresult cuStreamIsCapturing(CUstream s, CUstreamCaptureStatus* status) {
    *status = stream(s)->capture ? CU_STREAM_CAPTURE_STATUS_ACTIVE : CU_STREAM_CAPTURE_STATUS_NONE;
    return CUDA_SUCCESS;
}
CUresult cuStreamBeginCapture_v2(CUstream s, CUstreamCaptureMode) {
    MAY_FAIL(CUDA_ERROR_ILLEGAL_STATE);
    begin_graph(stream(s));
    return CUDA_SUCCESS;
}
CUresult cuStreamEndCapture(CUstream s, CUgraph* out) {
    MAY_FAIL(CUDA_ERROR_ILLEGAL_STATE);
    *out = reinterpret_cast<CUgraph>(end_graph(stream(s)));
    return *out ? CUDA_SUCCESS : CUDA_ERROR_ILLEGAL_STATE;
}
CUresult cuGraphInstantiateWithFlags(CUgraphExec* out, CUgraph graph, unsigned long long flags) {
    MAY_FAIL(CUDA_ERROR_OUT_OF_MEMORY);
    step(nullptr, "ready graph" + std::to_string(reinterpret_cast<Graph*>(graph)->id) + " flags "
         + std::to_string(flags));
    *out = reinterpret_cast<CUgraphExec>(new Graph(*reinterpret_cast<Graph*>(graph)));
    return CUDA_SUCCESS;
}
CUresult cuGraphLaunch(CUgraphExec graph, CUstream s) {
    MAY_FAIL(CUDA_ERROR_LAUNCH_FAILED);
    run_graph(stream(s), reinterpret_cast<const Graph*>(graph));
    return CUDA_SUCCESS;
}
CUresult cuGraphDestroy(CUgraph graph) { delete reinterpret_cast<Graph*>(graph); return CUDA_SUCCESS; }
CUresult cuGraphExecDestroy(CUgraphExec graph) { delete reinterpret_cast<Graph*>(graph); return CUDA_SUCCESS; }

}
