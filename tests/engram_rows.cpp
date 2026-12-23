// Build sparse 1214 shards and the original host dequantizer's token-major BF16 output.
#include "ds41_engram_hash_exact.hpp"
#include <cuda_fp8.h>

#include <bit>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>

using namespace ds41::engram;

// 07_engram_store.cuh: host_ue8m0_to_float, including both exceptional codes.
static float scale(uint8_t s) {
    if (s == 255) return 0.0f;
    return std::bit_cast<float>(s == 0 ? 0x00400000u : uint32_t(s) << 23);
}

int main() {
    static_assert(std::endian::native == std::endian::little);
    ExactHash hash;
    std::string error;
    if (!hash.load(ExactHash::kFilename, error) || !hash.exact()) return 1;
    std::ifstream meta(ExactHash::kFilename, std::ios::binary);
    meta.seekg(96); // v1 primes[2][24] follow the header and multipliers.
    for (int li : {0, 1}) {
        const int layer = ds41::kEngramLayers[li];
        uint32_t counts[24];
        if (!meta.read(reinterpret_cast<char*>(counts), sizeof counts)) return 1;
        BalancedShardHeaderV2 headers[4];
        std::ofstream shards[4];
        for (int rank = 0; rank < 4; ++rank) {
            auto& h = headers[rank];
            h.layer_id = layer;
            h.rank = rank;
            h.data_offset_bytes = (rank + 1) * kPageBytes;
            for (int j = 0; j < 24; ++j) {
                h.head_owner[j] = balanced_head_owner_mod(j, h.world_size);
                h.head_num_rows[j] = counts[j];
                h.head_global_start[j] = h.total_rows;
                h.total_rows += counts[j];
                h.head_local_start[j] = h.head_owner[j] == rank ? h.local_rows : kBalancedHeadNotOwned;
                if (h.head_owner[j] == rank) h.local_rows += counts[j];
            }
            uint8_t page[kPageBytes];
            encode_balanced_shard_header_v2(h, page);
            auto& file = shards[rank];
            file.exceptions(std::ios::failbit | std::ios::badbit);
            const auto name = "engram_L" + std::to_string(layer) + "_rank" + std::to_string(rank) + ".bin";
            file.open(name, std::ios::binary);
            const auto last = packed_page_file_offset(h.local_rows - 1);
            std::filesystem::resize_file(name, h.data_offset_bytes + last + kPageBytes);
            file.write(reinterpret_cast<const char*>(page), sizeof page);
        }

        std::ofstream expected("expected" + std::to_string(layer) + ".bin", std::ios::binary);
        expected.exceptions(std::ios::failbit | std::ios::badbit);
        std::map<uint64_t, size_t> seen;
        for (int n = 0; n < 64; ++n) {
            int64_t four[] = {n * 701, n * 31, n + 2, 2};
            uint64_t rows[24];
            if (!hash.row_ids(li, four, rows)) return 1;
            for (int j = 0; j < 24; ++j) {
                const int rank = headers[0].head_owner[j];
                const auto& h = headers[rank];
                uint64_t local;
                if (!balanced_shard_v2_map_row(h, j, rows[j], local)) return 1;
                // One row per scale covers every (scale, code) pair, including scale 255 where the host and
                // device disagree. Mix the scales within the remaining rows. Repeated IDs keep the same bytes.
                const auto number = seen.emplace(rows[j], seen.size()).first->second;
                uint8_t row[kPhysicalRowBytes];
                if (number < 256) {
                    for (int i = 0; i < 256; ++i) row[i] = static_cast<uint8_t>(i);
                    for (int i = 256; i < 264; ++i) row[i] = static_cast<uint8_t>(number);
                } else {
                    std::mt19937_64 rng((uint64_t(layer) << 32) | rows[j]);
                    for (auto& b : row) b = static_cast<uint8_t>(rng());
                }
                shards[rank].seekp(h.data_offset_bytes + packed_row_file_offset(local));
                shards[rank].write(reinterpret_cast<const char*>(row), sizeof row);

                __nv_bfloat16 values[256];
                for (int i = 0; i < 256; ++i) {
                    const auto w = std::bit_cast<__nv_fp8_e4m3>(row[i]);
                    values[i] = __float2bfloat16(float(w) * scale(row[256 + i / 32]));
                }
                expected.write(reinterpret_cast<const char*>(values), sizeof values);
            }
        }
        if (seen.size() < 256) return 1;
        expected.close();
        for (auto& file : shards) file.close();
    }
}
