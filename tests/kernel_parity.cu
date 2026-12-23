// Runs ds41-fast's own CUDA kernels on the inputs that kernels/ wrote, and compares their outputs with
// those of the Rust kernels, byte for byte. DS41 is a checkout of ds41-fast at the commit in upstreams.json.
// The kernels of src/runtime can't be included without the whole runtime, so awk copies those that this
// file names into kernel_parity.inc, with the helpers dev_copy_comp_kv_entry, dev_float_to_ordered_int,
// dev_ordered_int_to_float and dev_philox_gumbel_f64_update_warp_pruned:
//   awk 'FNR == NR { while (match($0, /rt_[a-z0-9_]+_kernel|dev_(copy|float|ordered|philox)_[a-z0-9_]+/)) { want[substr($0, RSTART, RLENGTH)]; $0 = substr($0, RSTART + RLENGTH) } next }
//        /^(\[\[maybe_unused\]\] )?__(global|device)__/ && match($0, /[a-z0-9_]+\(/) && (substr($0, RSTART, RLENGTH - 1) in want) { if (last ~ /^template/) print last; on = 1 }
//        on { print } /^}/ { on = 0 } { last = $0 }' tests/kernel_parity.cu $DS41/src/runtime/*.cuh > kernel_parity.inc
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -I$DS41 -I$DS41/include tests/kernel_parity.cu
//   ds41-oxide FOLDER && ./a.out FOLDER
#include "kernels/ds41_mxfp4_blackwell_mma.cu"

#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_kv_layout.hpp"
#include "ds41_moe_tetris.hpp"
#include "ds41_multislot_sync.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_pack.h"
#include "ds41_prefill_cqsp64_enc.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
static constexpr int kCsrParallelBlocks = 48; // as in 12_moe_router_csr.cuh
#include "kernel_parity.inc"
} // namespace
} // namespace ds41::runtime

__global__ void tile_kernel(const uint32_t* a, const uint32_t* b, const uint32_t* sa, const uint32_t* sb, float* out) {
    const int lane = blockIdx.x * 32 + threadIdx.x;
    uint32_t b0, b1;
    ds41::cuda::dev_expand_8fp4_to_mxf8f6f4_b(b[lane], b0, b1);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    ds41::cuda::dev_mma_m16n8k32_e4m3_e2m1(d0, d1, d2, d3, a[lane * 4], a[lane * 4 + 1], a[lane * 4 + 2],
                                           a[lane * 4 + 3], b0, b1, sa[lane], sb[lane]);
    out[lane * 4] = d0;
    out[lane * 4 + 1] = d1;
    out[lane * 4 + 2] = d2;
    out[lane * 4 + 3] = d3;
}

namespace {
std::string folder;
int failures = 0;

std::vector<char> read(const char* name) {
    std::ifstream file(folder + "/" + name, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    if (bytes.empty()) {
        std::fprintf(stderr, "%s/%s is missing or empty\n", folder.c_str(), name);
        std::exit(2);
    }
    return bytes;
}

void must(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template <class T>
T* device(const std::vector<char>& bytes) {
    T* on_device = nullptr;
    must(cudaMalloc(&on_device, bytes.size()));
    must(cudaMemcpy(on_device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    return on_device;
}

void compare(const char* name, const void* on_device) {
    const auto rust = read(name);
    std::vector<char> cpp(rust.size());
    must(cudaMemcpy(cpp.data(), on_device, cpp.size(), cudaMemcpyDeviceToHost));
    size_t wrong = 0;
    for (size_t i = 0; i < cpp.size(); ++i) wrong += cpp[i] != rust[i];
    std::printf("[%s] %s: %zu bytes, %zu differ\n", wrong ? "FAIL" : "PASS", name, cpp.size(), wrong);
    failures += wrong != 0;
}

// An input that the Rust program wrote, or a buffer of zeros.
template <class T>
T* given(const char* name) {
    return device<T>(read(name));
}

template <class T>
T* zeros(size_t count) {
    return device<T>(std::vector<char>(count * sizeof(T)));
}
} // namespace

namespace ds41::runtime {
namespace {
using Bf16 = __nv_bfloat16;

void slots() {
    // Entry 64 + 37 of a slot is entry 37 of its second page: page 2 for slot 1, and page 0 for slot 0.
    std::vector<int32_t> tables(2 * kNumKvSources * 2, -1);
    tables[(1 * kNumKvSources + 3) * 2 + 1] = 2;
    tables[(0 * kNumKvSources + 3) * 2 + 1] = 0;
    int32_t* on_device = nullptr;
    must(cudaMalloc(&on_device, tables.size() * 4));
    must(cudaMemcpy(on_device, tables.data(), tables.size() * 4, cudaMemcpyHostToDevice));
    auto* fp4 = given<uint8_t>("entry.fp4.before");
    auto* index = given<ds41::longctx::PackedIndexPage>("entry.index.before");
    auto* key = given<Bf16>("entry.key.before");
    auto* wide = given<Bf16>("entry.wide.before");
    rt_fork_copy_single_comp_entry_kernel<<<1, 256>>>(on_device, key, fp4, wide, index, 1, 0, 64 + 37, 3, 2);
    must(cudaGetLastError());
    compare("entry.fp4", fp4);
    compare("entry.index", index);
    compare("entry.key", key);
    compare("entry.wide", wide);

    auto* ring = given<Bf16>("ring.before");
    auto* saved = given<Bf16>("ring.saved.before");
    rt_fork_commit_win_ring_kernel<<<40, 256>>>(ring, 1, 0, 4094, 40, 4);
    compare("ring.commit", ring);
    rt_kv_win_ring_snapshot_kernel<<<dim3(2, 40, 5), 256>>>(ring, saved, 1, 125, 5, 40);
    compare("ring.saved", saved);
    ring = given<Bf16>("ring.later");
    rt_kv_win_ring_restore_kernel<<<dim3(2, 40, 3), 256>>>(saved, ring, 1, 125, 127, 3, 40);
    must(cudaGetLastError());
    compare("ring.restored", ring);

    ds41::multislot_sync::SpecSnapshotBatchMeta meta;
    meta.count = 2;
    meta.items[0] = {2, 300, 4};
    meta.items[1] = {0, 125, 9};
    auto* batch = given<Bf16>("batch.saved.before");
    auto* batch_key = given<float>("batch.key.before");
    auto* batch_score = given<float>("batch.score.before");
    auto* batch_at = given<int32_t>("batch.at.before");
    auto* batch_base = given<int32_t>("batch.base.before");
    auto* batch_even = given<int32_t>("batch.even.before");
    rt_kv_spec_snapshot_batch_kernel<<<dim3(41, 2), 256>>>(
        given<Bf16>("batch.ring"), batch, given<float>("batch.key.live"), given<float>("batch.score.live"),
        given<int32_t>("batch.at.live"), batch_key, batch_score, batch_at, batch_base, batch_even, meta, 40);
    must(cudaGetLastError());
    compare("batch.saved", batch);
    compare("batch.key", batch_key);
    compare("batch.score", batch_score);
    compare("batch.at", batch_at);
    compare("batch.base", batch_base);
    compare("batch.even", batch_even);

    auto* carry_key = given<float>("carry.key.before");
    auto* carry_score = given<float>("carry.score.before");
    auto* carry_at = given<int32_t>("carry.at.before");
    auto* even_key = given<float>("carry.even_key");
    auto* even_score = given<float>("carry.even_score");
    for (const auto& [slot, length] : {std::pair{1, 9}, std::pair{0, 7}}) {
        rt_kv_restore_carry_kernel<<<3, 256>>>(
            given<float>("carry.saved_key"), given<float>("carry.saved_score"), given<int32_t>("carry.saved_at"),
            even_key, even_score, given<int32_t>("carry.even_at"), carry_key, carry_score, carry_at, slot, length);
    }
    must(cudaGetLastError());
    compare("carry.key", carry_key);
    compare("carry.score", carry_score);
    compare("carry.at", carry_at);
    carry_at = given<int32_t>("fork.at.before");
    rt_fork_commit_carry_from_spec_even_kernel<<<3, 256>>>(even_key, even_score, given<int32_t>("fork.even_at"),
                                                           carry_key, carry_score, carry_at, 1, 0, 10);
    must(cudaGetLastError());
    compare("fork.key", carry_key);
    compare("fork.score", carry_score);
    compare("fork.at", carry_at);

    auto* streams = given<Bf16>("gather.streams.before");
    auto* mix = given<float>("gather.mix.before");
    rt_gather_slots_last_hidden_h4_kernel<<<4, 256>>>(given<Bf16>("gather.hidden"), given<int32_t>("gather.slots"),
                                                      streams, mix, 4, 3);
    must(cudaGetLastError());
    compare("gather.streams", streams);
    compare("gather.mix", mix);

    auto* values = zeros<Bf16>(13 * 512);
    ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<2, 256>>>(given<uint8_t>("window.packed"), values,
                                                                             13);
    must(cudaGetLastError());
    compare("window.values", values);

    auto* faults = zeros<uint32_t>(6);
    rt_row_fault_kernel<<<6, 256>>>(given<Bf16>("faults.rows"), faults, 6, 5120);
    must(cudaGetLastError());
    compare("faults.out", faults);

    auto* scores = given<double>("pack.scores");
    auto* ids = given<int32_t>("pack.ids");
    auto* out = zeros<DistributedArgmaxCandidate>(70);
    rt_lm_head_pack_arg_cands_kernel<<<3, 32>>>(
        scores, ids, out, 70, nullptr, 0u, given<uint32_t>("pack.faults"), given<uint32_t>("pack.fault_at"),
        given<uint32_t>("pack.cleared"), given<int32_t>("pack.slots"), given<int32_t>("pack.positions"));
    compare("pack.out", out);
    const uint32_t newer = 5;
    auto* fault = device<uint32_t>(std::vector<char>(reinterpret_cast<const char*>(&newer),
                                                     reinterpret_cast<const char*>(&newer + 1)));
    rt_lm_head_pack_arg_cands_kernel<<<3, 32>>>(scores, ids, out, 70, fault, 4u);
    compare("pack.all", out);
    rt_lm_head_pack_arg_cands_kernel<<<3, 32>>>(scores, ids, out, 70, fault, 5u);
    must(cudaGetLastError());
    compare("pack.none", out);
}

void small() {
    auto* tokens = given<int32_t>("embed.tokens");
    for (const bool is_wide : {true, false}) {
        auto* streams = zeros<Bf16>(7 * 4 * 5120);
        auto* mix = zeros<float>(28);
        const void* table = is_wide ? given<char>("embed.wide") : given<char>("embed.narrow");
        rt_embed_mhc_init_kernel<<<dim3(20, 7), 256>>>(
            tokens, table, is_wide ? ds41::pack::DTYPE_F32 : ds41::pack::DTYPE_BF16, streams, mix, 7, 5120, 11);
        must(cudaGetLastError());
        compare(is_wide ? "embed.wide.streams" : "embed.narrow.streams", streams);
        compare(is_wide ? "embed.wide.mix" : "embed.narrow.mix", mix);
    }

    auto* scales = zeros<float>(3);
    rt_mhc_rsqrt_kernel<<<3, 256>>>(given<Bf16>("rms.streams"), scales, 3, 20480, 1e-6f);
    must(cudaGetLastError());
    compare("rms.scales", scales);

    auto* last = zeros<float>(300);
    rt_glp_rsqrt_final_kernel<<<2, 256>>>(given<double>("last.sums"), last, 300, 1e-6f);
    must(cudaGetLastError());
    compare("last.scales", last);

    auto* mixes = zeros<float>(48);
    rt_mhc_project_kernel<<<dim3(1, 2), 256>>>(
        given<Bf16>("project.streams"), given<float>("project.weights"), ds41::pack::DTYPE_F32, mixes, 2, 20480, 1e-6f);
    must(cudaGetLastError());
    compare("project.mixes", mixes);

    // The C++ takes the four rows that get one of the image: 0, 2, 3 and 5.
    auto* rows = zeros<uint32_t>(4);
    auto* of = zeros<uint32_t>(4);
    const uint32_t to[4] = {0, 2, 3, 5}, from[4] = {2, 0, 1, 2};
    must(cudaMemcpy(rows, to, sizeof(to), cudaMemcpyDefault));
    must(cudaMemcpy(of, from, sizeof(from), cudaMemcpyDefault));
    for (const std::string name : {"any", "whole", "other", "failed"}) {
        auto* streams = given<Bf16>("image.before");
        const auto* record = given<ds41::vision::VisionRxCompletion>(("image." + name + ".record").c_str());
        rt_vision_inject_mhc_kernel<<<dim3(20, 4), 256>>>(
            given<Bf16>("image.rows"), rows, of, streams, 4, 5120, name == "any" ? nullptr : record, 9);
        must(cudaGetLastError());
        compare(("image." + name + ".streams").c_str(), streams);
    }

    auto* fp8 = given<Bf16>("round.values");
    auto* fp4 = given<Bf16>("round.values");
    rt_act_quant_dequant_fp8_inplace_kernel<<<10, 128>>>(fp8, 37, 32);
    rt_fp4_quant_dequant_ue8m0_inplace_kernel<<<10, 128>>>(fp4, 37, 32);
    must(cudaGetLastError());
    compare("round.fp8", fp8);
    compare("round.fp4", fp4);

    auto* experts = given<int32_t>("route.experts");
    auto* packed = zeros<uint16_t>(5000);
    rt_tetris_pack_eids_kernel<<<40, 128>>>(experts, packed, 5000);
    compare("route.packed", packed);
    auto* counts = zeros<int32_t>(48 * 384);
    rt_moe_pack_csr_hist_kernel<<<48, 256>>>(experts, 5000, counts);
    must(cudaGetLastError());
    compare("route.counts", counts);
    auto* active = zeros<int32_t>(384);
    auto* starts = zeros<int32_t>(385);
    auto* actives = zeros<int32_t>(1);
    auto* tile_expert = zeros<int32_t>(2048);
    auto* tile_first = zeros<int32_t>(2048);
    auto* tiles = zeros<int32_t>(1);
    rt_moe_pack_csr_scan_kernel<<<1, 384>>>(counts, active, starts, actives, 5, tile_expert, tile_first, tiles);
    must(cudaGetLastError());
    compare("route.places", counts);
    compare("route.active", active);
    compare("route.starts", starts);
    compare("route.actives", actives);
    compare("route.tile_expert", tile_expert);
    compare("route.tile_first", tile_first);
    compare("route.tiles", tiles);
}

void head() {
    auto* logits = given<float>("logits.in");
    auto* found = given<uint32_t>("logits.before");
    rt_logits_nonfinite_kernel<<<40, 256>>>(logits, found, 40, 1000);
    compare("logits.found", found);
    auto* kept = given<uint32_t>("logits.before");
    rt_logits_fault_or_kernel<<<40, 256>>>(logits, kept, 40, 1000);
    compare("logits.kept", kept);
    auto* drafts = given<uint32_t>("logits.before");
    rt_logits_fault_or_slot_kernel<<<8, 256>>>(logits, drafts, 2, 11, 8, 0x77u, 1000);
    must(cudaGetLastError());
    compare("logits.drafts", drafts);

    static_assert(sizeof(DistributedArgmaxCandidate) == 16);
    auto* best = zeros<DistributedArgmaxCandidate>(50);
    rt_lm_head_reduce4_argmax_kernel<<<2, 32>>>(given<DistributedArgmaxCandidate>("ranks.in"), best, 50);
    compare("ranks.out", best);

    auto* scores = zeros<double>(10);
    auto* tokens = zeros<int32_t>(10);
    rt_lm_head_local_argmax_kernel<true><<<10, 256>>>(
        given<float>("choose.logits"), given<uint64_t>("choose.seeds"), given<uint64_t>("choose.positions"),
        given<float>("choose.temperatures"), scores, tokens, 10, 3000, 3000, given<uint32_t>("choose.allowed"),
        given<uint8_t>("choose.limited"), 2 * 3000 / 32 + 1);
    must(cudaGetLastError());
    compare("choose.scores", scores);
    compare("choose.tokens", tokens);
}

void mhc() {
    constexpr int rows = 3;
    auto* streams = given<Bf16>("mix.streams");
    auto* weights = given<float>("mix.weights");
    auto* norm = given<Bf16>("mix.norm");
    auto* out = zeros<Bf16>(rows * kHiddenSize);
    auto* codes = zeros<uint8_t>(rows * kHiddenSize);
    auto* scales = zeros<uint8_t>(rows * kHiddenSize / 32);
    rt_mhc_pre_mix_rmsnorm_kernel<<<rows, 256>>>(streams, weights, norm, pack::DTYPE_BF16, out, rows, kHiddenSize, 1e-6f,
                                                 codes, scales);
    must(cudaGetLastError());
    compare("mix.out", out);
    compare("mix.codes", codes);
    compare("mix.scales", scales);
    auto* before = zeros<Bf16>(rows * kHiddenSize);
    rt_mhc_pre_mix_rmsnorm_kernel<<<rows, 256>>>(streams, weights, norm, pack::DTYPE_BF16, out, rows, kHiddenSize, 1e-6f,
                                                 nullptr, nullptr, before);
    must(cudaGetLastError());
    compare("mix.final", out);
    compare("mix.before", before);
    rt_mhc_pre_mix_rmsnorm_kernel<<<rows, 256>>>(streams, weights, nullptr, 0u, out, rows, kHiddenSize, 1e-6f);
    must(cudaGetLastError());
    compare("mix.plain", out);

    auto* post = given<float>("update.post");
    auto* matrix = given<float>("update.matrix");
    auto* updated = zeros<Bf16>(rows * 4 * kHiddenSize);
    rt_mhc_post_update_kernel<false><<<dim3(3, rows), 256>>>(streams, given<float>("update.wide"), post, matrix,
                                                             updated, rows, kHiddenSize);
    must(cudaGetLastError());
    compare("update.of_wide", updated);
    updated = zeros<Bf16>(rows * 4 * kHiddenSize);
    rt_mhc_post_update_kernel<true><<<dim3(3, rows), 256>>>(streams, given<Bf16>("update.bands"), post, matrix, updated,
                                                            rows, kHiddenSize, kHiddenSize / 2);
    must(cudaGetLastError());
    compare("update.of_bands", updated);

    constexpr int few = 5;
    auto* factors = given<float>("balance.factors");
    auto* offsets = given<float>("balance.offsets");
    auto* row_scales = given<float>("balance.scales");
    for (const int parts : {0, 4, 8, 16, 40}) {
        const std::string name = "balance." + std::to_string(parts);
        auto* numbers = given<float>(name.c_str());
        auto* before_layer = zeros<float>(few * 4);
        auto* after_layer = zeros<float>(few * 4);
        auto* mixing = zeros<float>(few * 16);
        rt_mhc_split_sinkhorn_kernel<<<few, 16>>>(numbers, factors, pack::DTYPE_F32, offsets, pack::DTYPE_F32,
                                                  before_layer, after_layer, mixing, few, parts ? numbers : nullptr,
                                                  parts ? row_scales : nullptr, parts ? parts : 4);
        must(cudaGetLastError());
        compare((name + ".before").c_str(), before_layer);
        compare((name + ".after").c_str(), after_layer);
        compare((name + ".matrix").c_str(), mixing);
    }
}
} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    folder = argv[1];

    const auto input = read("quant.input");
    constexpr int cols = 5120;
    const int rows = static_cast<int>(input.size() / sizeof(float) / cols);
    auto* fp8 = device<uint8_t>(std::vector<char>(input.size() / 4));
    auto* scales = device<uint8_t>(std::vector<char>(input.size() / 128));
    ds41::cuda::ds41_act_quant_mxfp8_kernel<<<(rows * (cols / 32) + 3) / 4, 128>>>(device<float>(input), fp8, scales,
                                                                                 rows, cols);
    must(cudaGetLastError());

    const auto a = read("tile.a");
    auto* out = device<float>(std::vector<char>(a.size()));
    tile_kernel<<<static_cast<int>(a.size() / 512), 32>>>(device<uint32_t>(a), device<uint32_t>(read("tile.b")),
                                                          device<uint32_t>(read("tile.scale_a")),
                                                          device<uint32_t>(read("tile.scale_b")), out);
    must(cudaGetLastError());
    must(cudaDeviceSynchronize());

    compare("quant.fp8", fp8);
    compare("quant.scales", scales);
    compare("tile.out", out);
    ds41::runtime::slots();
    ds41::runtime::small();
    ds41::runtime::head();
    ds41::runtime::mhc();
    return failures != 0;
}
