// How an ARM64 program under qemu-aarch64 asks for `tests/ptx/interpret.cpp` outside of the emulation: `outside.cpp` in
// the program calls `getrandom` with flags that no kernel knows. QEMU passes this on to its C library,
// and `inside_qemu.cpp`, which is loaded before that, does what is asked. With `-B 0` the program has its memory at the
// same addresses as QEMU, so both see the same `Asked`.
#pragma once
#include <cstdint>

constexpr unsigned kAsks = 0x6b720000;  // the flags
constexpr uint64_t kSign = 0x6b72656c736e6564;

struct Asked {
    uint64_t sign = kSign;
    uint64_t what;                  // which function: `error`, `open`, `params` or `run`
    uint64_t arguments[17] = {};
    int64_t result = 0;             // a number, or how long the text is, or -1 for none
    char* text = nullptr;           // where a text goes, if there is room for it
    uint64_t room = 0;
    uint64_t done = 0;
};
enum : uint64_t { kError, kOpen, kParams, kRun };
