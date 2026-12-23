// The numbers of a row: 256 of them in bf16, as `init_dequant_lut` and `dequant_row_to_bf16` of
// `src/engine/07_engram_store.cuh` make them. `decode.inc` has two functions of that file; see build.sh.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstring>

namespace store {
#include "decode.inc"

struct Table {
    uint16_t bits[256][256];
    Table() {
        for (int s = 0; s < 256; ++s)
            for (int w = 0; w < 256; ++w) {
                const __nv_bfloat16 value =
                    __float2bfloat16(host_fp8_e4m3_to_float(uint8_t(w)) * host_ue8m0_to_float(uint8_t(s)));
                std::memcpy(&bits[s][w], &value, 2);
            }
    }
};

inline void decoded(const uint8_t* row, uint8_t* out) {
    static const Table table;
    for (int i = 0; i < 256; ++i) std::memcpy(out + 2 * i, &table.bits[row[256 + i / 32]][row[i]], 2);
}
}  // namespace store
