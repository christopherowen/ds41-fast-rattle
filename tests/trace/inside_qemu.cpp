// For `LD_PRELOAD=inside_qemu.so qemu-aarch64`: carries out what `outside.cpp` asks for, with the interpreter for this
// computer's own processor. Ubuntu's QEMU takes no plugins, so this stands in for `syscall` of its C library.
#include "outside.hpp"

#include <cerrno>
#include <cstdarg>
#include <cstring>
#include <sys/syscall.h>
#include <thread>

extern "C" {
const char* px_error();
void* px_open(const char* path);
const char* px_params(void* module, const char* kernel);
int px_run(void* module, const char* kernel, const int* grid, const int* block, const void* params, uint64_t nparams,
           uint64_t shared, const uint64_t* buffers, int count, const char* names, int jobs, uint64_t limit, int flip,
           int reverse, int races, uint64_t seed, uint64_t* ran);
}

namespace {

template <class T> T* at(uint64_t word) { return reinterpret_cast<T*>(word); }

int64_t tell(Asked& it, const char* text) {
    if (!text) return -1;
    const uint64_t size = std::strlen(text);
    if (size <= it.room) std::memcpy(it.text, text, size);
    return static_cast<int64_t>(size);
}

void carry_out(Asked& it) {
    const uint64_t* a = it.arguments;
    switch (it.what) {
        case kError: it.result = tell(it, px_error()); break;
        case kOpen: it.result = reinterpret_cast<int64_t>(px_open(at<char>(a[0]))); break;
        case kParams: it.result = tell(it, px_params(at<void>(a[0]), at<char>(a[1]))); break;
        case kRun:
            it.result = px_run(at<void>(a[0]), at<char>(a[1]), at<int>(a[2]), at<int>(a[3]), at<void>(a[4]), a[5], a[6],
                               at<uint64_t>(a[7]), static_cast<int>(a[8]), at<char>(a[9]), static_cast<int>(a[10]),
                               a[11], static_cast<int>(a[12]), static_cast<int>(a[13]), static_cast<int>(a[14]), a[15],
                               at<uint64_t>(a[16]));
            break;
        default: return;
    }
    __atomic_store_n(&it.done, 1, __ATOMIC_SEQ_CST);
}

}  // namespace

// QEMU calls this for the program's `getrandom`, and for a few others.
extern "C" long syscall(long number, ...) {
    va_list all;
    va_start(all, number);
    long a[6];
    for (long& each : a) each = va_arg(all, long);
    va_end(all);
    Asked* const it = reinterpret_cast<Asked*>(a[0]);
    if (number == SYS_getrandom && static_cast<unsigned>(a[2]) == kAsks && a[1] == sizeof(Asked) && it->sign == kSign) {
        // QEMU gives its threads small stacks.
        std::thread([it] { carry_out(*it); }).join();
        return sizeof(Asked);
    }
    long result;
    register long r10 asm("r10") = a[3];
    register long r8 asm("r8") = a[4];
    register long r9 asm("r9") = a[5];
    asm volatile("syscall" : "=a"(result) : "a"(number), "D"(a[0]), "S"(a[1]), "d"(a[2]), "r"(r10), "r"(r8), "r"(r9)
                 : "rcx", "r11", "memory");
    if (result < 0 && result > -4096) {
        errno = static_cast<int>(-result);
        return -1;
    }
    return result;
}
