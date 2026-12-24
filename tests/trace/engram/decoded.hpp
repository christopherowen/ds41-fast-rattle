// The numbers that the GPU gives for one row. The CPU functions from ds41-fast's `07_engram_store.cuh`
// (see build.sh) agree with the kernel except for scale 255: its CPU gives zero, its GPU a NaN.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <bit>
#include <cstdint>
#include <cstring>

namespace store {
#include "decode.inc"

struct Table {
    uint16_t bits[256][256];
    Table() {
        for (int s = 0; s < 256; ++s) {
            const float scale = s == 255 ? std::bit_cast<float>(0x7fc00000u) : host_ue8m0_to_float(uint8_t(s));
            for (int w = 0; w < 256; ++w) {
                const __nv_bfloat16 value = __float2bfloat16(host_fp8_e4m3_to_float(uint8_t(w)) * scale);
                std::memcpy(&bits[s][w], &value, 2);
            }
        }
    }
};

inline void decoded(const uint8_t* row, uint8_t* out) {
    static const Table table;
    for (int i = 0; i < 256; ++i) std::memcpy(out + 2 * i, &table.bits[row[256 + i / 32]][row[i]], 2);
}
}  // namespace store
