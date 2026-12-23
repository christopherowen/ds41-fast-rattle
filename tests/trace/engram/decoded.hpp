// The numbers of a row: 256 of them in bf16, as `init_dequant_lut` and `dequant_row_to_bf16` of
// `src/engine/07_engram_store.cuh` make them. `decode.inc` has two functions of that file; see build.sh.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstring>

namespace store {
#include "decode.inc"

inline void decoded(const uint8_t* row, uint8_t* out) {
    for (int i = 0; i < 256; ++i) {
        const __nv_bfloat16 value =
            __float2bfloat16(host_fp8_e4m3_to_float(row[i]) * host_ue8m0_to_float(row[256 + i / 32]));
        std::memcpy(out + 2 * i, &value, 2);
    }
}
}  // namespace store
