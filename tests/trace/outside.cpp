// The functions of `tests/ptx/interpret.cpp` that `live.cpp` calls, for a program under qemu-aarch64: see
// `outside.hpp`. The interpreter stands for the GPU, which isn't an ARM64 processor either. Emulated it would take
// hours.
#include "outside.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

template <class T> uint64_t word(T* it) { return reinterpret_cast<uint64_t>(it); }
uint64_t word(int it) { return static_cast<uint64_t>(static_cast<int64_t>(it)); }

int64_t ask(uint64_t what, std::initializer_list<uint64_t> arguments, std::string* text = nullptr) {
    Asked it{.what = what};
    size_t count = 0;
    for (const uint64_t each : arguments) it.arguments[count++] = each;
    if (text) { text->resize(1 << 16); it.text = text->data(); it.room = text->size(); }
    syscall(SYS_getrandom, &it, sizeof it, kAsks);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (!it.done) {
        std::fprintf(stderr, "outside: inside_qemu.so isn't loaded\n");
        std::_Exit(3);
    }
    if (text) {
        if (it.result > static_cast<int64_t>(it.room)) {
            text->resize(static_cast<size_t>(it.result));
            it.text = text->data(); it.room = text->size(); it.done = 0;
            syscall(SYS_getrandom, &it, sizeof it, kAsks);
        }
        text->resize(it.result < 0 ? 0 : static_cast<size_t>(it.result));
    }
    return it.result;
}

}  // namespace

extern "C" {

const char* px_error() {
    static std::string text;
    ask(kError, {}, &text);
    return text.c_str();
}
void* px_open(const char* path) { return reinterpret_cast<void*>(ask(kOpen, {word(path)})); }
const char* px_params(void* module, const char* kernel) {
    static std::string text;
    return ask(kParams, {word(module), word(kernel)}, &text) < 0 ? nullptr : text.c_str();
}
int px_run(void* module, const char* kernel, const int* grid, const int* block, const void* params, uint64_t nparams,
           uint64_t shared, const uint64_t* buffers, int count, const char* names, int jobs, uint64_t limit, int flip,
           int reverse, int races, uint64_t seed, uint64_t* ran) {
    return static_cast<int>(ask(kRun,
        {word(module), word(kernel), word(grid), word(block), word(params), nparams, shared, word(buffers), word(count),
         word(names), word(jobs), limit, word(flip), word(reverse), word(races), seed, word(ran)}));
}

}
