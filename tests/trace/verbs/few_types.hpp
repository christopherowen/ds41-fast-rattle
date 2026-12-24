// The few types that `original.cpp` and `ds41_sparknet_transport.cuh` need of ds41-fast's largest header and of CUDA's.
#pragma once
#include <array>
#include <cstdint>
#include <memory>

struct __nv_bfloat16 { uint16_t bits; };
namespace ds41::engram { inline constexpr size_t kPhysicalRowBytes = 264, kSparseA2aEntryBytes = 268; }
namespace ds41::runtime { struct DistributedArgmaxCandidate { double score = -1e300; int32_t token_id = 0;
    int32_t pad = 0; }; }
