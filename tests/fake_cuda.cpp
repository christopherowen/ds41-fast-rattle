// The few functions of the CUDA runtime that `Ds41KvPool` calls, on memory of the host. A kernel does nothing. And the one
// that gives back what sorting still holds: nothing here, and that is given back.
#include <cstdlib>
#include <cstring>

extern "C" {
int cudaMalloc(void** out, size_t bytes) { *out = std::calloc(1, bytes ? bytes : 1); return *out ? 0 : 2; }
int cudaFree(void* memory) { std::free(memory); return 0; }
int cudaHostAlloc(void** out, size_t bytes, unsigned) { return cudaMalloc(out, bytes); }
int cudaFreeHost(void* memory) { return cudaFree(memory); }
int cudaMemcpy(void* to, const void* from, size_t bytes, int) { std::memmove(to, from, bytes); return 0; }
int cudaMemcpyAsync(void* to, const void* from, size_t bytes, int, void*) { std::memmove(to, from, bytes); return 0; }
int cudaMemset(void* to, int value, size_t bytes) { std::memset(to, value, bytes); return 0; }
int cudaMemsetAsync(void* to, int value, size_t bytes, void*) { std::memset(to, value, bytes); return 0; }
int cudaStreamSynchronize(void*) { return 0; }
int cudaGetLastError() { return 0; }
int cudaPeekAtLastError() { return 0; }

struct Size { unsigned x, y, z; };
unsigned __cudaPushCallConfiguration(Size, Size, size_t, void*) { return 0; }
unsigned __cudaPopCallConfiguration(Size*, Size*, size_t*, void*) { return 0; }
int __cudaLaunchKernel(void*, Size, Size, void**, size_t, void*) { return 0; }
void** __cudaRegisterFatBinary(void*) { static void* handle; return &handle; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*) {}
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int) {}
char __cudaInitModule(void**) { return 0; }
int __cudaGetKernel(void** kernel, const void* entry) { *kernel = const_cast<void*>(entry); return 0; }
}

namespace ds41::page_kinds { bool give_back_rest() noexcept { return true; } }
