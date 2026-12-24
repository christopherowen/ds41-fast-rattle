// Runs both kernels on a Spark. First every pair of a scale and a code, then the rows fetched by engram_rank,
// without the headers of its fetches. The columns of each row must also agree with the stand-in for the GPU.
#include "decoded.hpp"
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* why = nullptr;
    cuGetErrorString(result, &why);
    std::fprintf(stderr, "CUDA %d: %s\n", int(result), why ? why : "unknown error");
    std::exit(1);
}

constexpr size_t batch = 4096, guard = 256;
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const size_t expected = std::strtoull(argv[3], nullptr, 10);
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    char name[128];
    check(cuDeviceGetName(name, sizeof(name), device));
    std::printf("Checking decode_rows on %s\n", name);
    CUcontext context;
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    CUmodule original, port;
    CUfunction cpp, rust;
    check(cuModuleLoad(&original, argv[1]));
    check(cuModuleLoad(&port, argv[2]));
    check(cuModuleGetFunction(&cpp, original, "rt_engram_dequant_264b_to_bf16_kernel"));
    check(cuModuleGetFunction(&rust, port, "decode_rows"));

    CUdeviceptr source, space;
    check(cuMemAlloc(&source, 264 * batch));
    check(cuMemAlloc(&space, 512 * batch + 2 * guard));
    CUdeviceptr to = space + guard;
    std::vector<uint8_t> rows(264 * batch);
    std::vector<uint16_t> left(256 * batch + guard), right(left.size());
    for (size_t s = 0; s < 256; ++s) {
        for (int w = 0; w < 256; ++w) rows[264 * s + w] = uint8_t(w);
        std::memset(&rows[264 * s + 256], int(s), 8);
    }
    size_t total = 0, count = 256;
    while (count) {
        size_t bytes = count * 264, words = count * 256;
        check(cuMemcpyHtoD(source, rows.data(), bytes));
        void* a[] = {&source, &to, &count};
        uint32_t n = uint32_t(count);
        void* b[] = {&source, &bytes, &to, &words, &n};
        // Different fills catch unwritten words even when both kernels skip them. Launch an extra block as in streams.py.
        for (int k = 0; k < 2; ++k) {
            const size_t size = 2 * words + 2 * guard;
            check(cuMemsetD8(space, k ? 0x55 : 0xaa, size));
            check(cuLaunchKernel(k ? rust : cpp, count + 1, 1, 1, 256, 1, 1, 0, nullptr, k ? b : a, nullptr));
            auto* got = k ? right.data() : left.data();
            check(cuMemcpyDtoH(got, space, size));
            for (size_t i = 0; i < guard / 2; ++i) {
                const uint16_t fill = k ? 0x5555 : 0xaaaa;
                if (got[i] != fill || got[guard / 2 + words + i] != fill) {
                    std::fprintf(stderr, "%s wrote outside the rows\n", k ? "Rust" : "C++");
                    return 1;
                }
            }
        }
        for (size_t i = 0; i < count; ++i) {
            uint16_t standin[256];
            const auto* row = &rows[264 * i];
            store::decoded(row, reinterpret_cast<uint8_t*>(standin));
            for (int j = 0; j < 256; ++j) {
                const size_t at = guard / 2 + 256 * i + j;
                if (left[at] != right[at] || left[at] != standin[j]) {
                    std::fprintf(stderr, "row %zu, column %d, scale %u, code %u: C++ %04x, Rust %04x, stand-in %04x\n",
                        total + i, j, row[256 + j / 32], row[j], left[at], right[at], standin[j]);
                    return 1;
                }
            }
        }
        if (total == 0) {
            // Report the difference from ds41-fast's CPU, not a requirement that it keep the bug.
            size_t differences = 0, other = 0;
            for (int s = 0; s < 256; ++s) for (int w = 0; w < 256; ++w) {
                const auto cpu = __float2bfloat16(store::host_fp8_e4m3_to_float(w) * store::host_ue8m0_to_float(s));
                if (std::memcmp(&cpu, &left[guard / 2 + s * 256 + w], 2)) {
                    ++differences;
                    if (s != 255) ++other;
                }
            }
            std::printf("ds41-fast CPU vs GPU: %zu of 65536 pairs differ, %zu outside scale 255\n", differences, other);
        }
        total += count;
        const size_t read = std::fread(rows.data(), 1, rows.size(), stdin);
        if (std::ferror(stdin) || read % 264) return 1;
        count = read / 264;
    }
    check(cuMemFree(source));
    check(cuMemFree(space));
    check(cuModuleUnload(original));
    check(cuModuleUnload(port));
    check(cuDevicePrimaryCtxRelease(device));
    if (total - 256 != expected) {
        std::fprintf(stderr, "got %zu rows from the ranks, expected %zu\n", total - 256, expected);
        return 1;
    }
    std::printf("Both kernels and the stand-in agree on all 65536 pairs and %zu fetched rows\n", total - 256);
}
