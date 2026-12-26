// The other three ranks: hooks for ds41-fast's runtime in the place of those from `ClusterMesh::make_comm_hooks`.
// Each leaves a line with its buffers, and calls what it was given to call. The settings are those that
// the cluster's start script leaves in place, with the direct ring running.
#pragma once
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_tp4_runtime.hpp"
#include "recorder.hpp"

#include <cstring>
#include <type_traits>

namespace trace {

template <class T> void put(std::vector<const void*>& addresses, std::vector<uint64_t>& numbers, T value) {
    if constexpr (std::is_pointer_v<T>) {
        addresses.push_back(value);
        numbers.push_back(0);
    } else {
        addresses.push_back(nullptr);
        numbers.push_back(static_cast<uint64_t>(value));
    }
}
template <class... T> void call(cudaStream_t stream, const char* name, T... values) {
    std::vector<const void*> addresses;
    std::vector<uint64_t> numbers;
    (put(addresses, numbers, values), ...);
    trace_call(stream, (std::string("ring ") + name).c_str(), addresses.data(), numbers.data(),
               static_cast<int>(addresses.size()));
}

inline ds41::runtime::Tp4CommHooks hooks(int rank) {
    using ds41::runtime::Tp4CommHooks;
    using Stream = cudaStream_t;
    // Which sum it is, of the attention or of the experts. Only a ring of cables reads that.
    using Site = ds41::comm::RingArSite;
    Tp4CommHooks h;
    // What runs while the bytes are on their way: set before the next sum, and called once in it.
    static std::function<bool(cudaStream_t)> meanwhile;
    const auto sent = [](Stream s) {
        if (!meanwhile) return true;
        auto run = std::move(meanwhile);
        meanwhile = nullptr;
        return run(s);
    };
    // The same after a line that says that a sum is on its way. The next one stands for the kernels that wait for it.
    const auto until_taken = [=](Stream s) {
        if (!meanwhile) return true;
        const bool good = sent(s);
        call(s, "sum_end");
        return good;
    };
    void* control = allocate("ring_control", 1 << 16);
    void* state = allocate("ring_state", 1 << 16);
    // The host reads what the ring has seen there, so nothing in it may say that the ring stopped.
    h.allreduce_f32 = [=](float* d, size_t n, Stream s, uint32_t) { call(s, "sum", d, n); return until_taken(s); };
    h.allreduce_f32_bf16ag = [=](float* d, size_t n, Stream s, uint32_t) {
        call(s, "sum_bf16", d, n);
        return until_taken(s);
    };
    h.allreduce_argmax = [](ds41::runtime::DistributedArgmaxCandidate* c, int m, uint32_t) {
        call(nullptr, "best", m);
        for (int i = 0; i < m; ++i) if (c[i].token_id < 0) c[i].token_id = 7;
        return true;
    };
    h.allgather_host_small = [](const void* in, void* out, size_t bytes, uint32_t) {
        call(nullptr, "gather_host", bytes);
        for (int r = 0; r < 4; ++r) std::memmove(static_cast<char*>(out) + r * bytes, in, bytes);
        return true;
    };
    // v0.19.0 has one more argument here.
    h.vote_bool = [](bool ok, bool* all, uint32_t, auto...) {
        call(nullptr, "vote", static_cast<int>(ok));
        *all = ok;
        return true;
    };
    h.is_graph_capturable = true;
    h.graph_max_allreduce_elems = 1024u * 5120u;
#define MIXES const __nv_bfloat16 *h4, const float *post, const float *comb, const float *pre, \
              const __nv_bfloat16 *norm, __nv_bfloat16 *h4_out, float *rsqrt, __nv_bfloat16 *x, uint8_t *fp8, \
              uint8_t *scale, void *scratch, int m, int wide, float
#define GIVEN h4, post, comb, pre, norm, h4_out, rsqrt, x, fp8, scale, scratch, m, wide
    h.allreduce_f32_fused_mhc_epilogue = [=](const float* self, MIXES, Site, Stream s, uint32_t, bool* done) {
        call(s, "sum_mix", self, GIVEN);
        if (done) *done = true;
        return sent(s);
    };
    h.allreduce_f32_dspark_fused_mhc = [=](const Tp4CommHooks::DsparkFusedRingMhcParams& p, Stream s, uint32_t,
                                           bool* done) {
        call(s, "sum_mix_draft", p.d_self_f32, p.d_h4_in, p.d_hc_post, p.d_hc_comb, p.d_next_pre_mix, p.d_next_norm_w,
             p.next_norm_dtype,
             p.d_h4_out, p.d_out_rsqrt, p.d_x_out, p.d_act_fp8_out, p.d_act_sc_out, p.d_x_pre_out, p.M, p.B, p.blk, p.H,
             p.dedup_in, p.write_fp8, p.write_x_pre, p.direct_mr_already_signaled, p.direct_mr_use_rsag);
        if (p.after_stage_cb && !p.after_stage_cb(s)) return false;
        call(s, "sum_mix_draft_wait");
        if (p.after_wait_cb && !p.after_wait_cb(s)) return false;
        if (done) *done = true;
        return sent(s);
    };
    h.wormhole_roce_enabled = h.wormhole_high_m_rsag_enabled = true;
    h.wormhole_ring_ctrl_dev = h.direct_mr_ring_ctrl_dev = control;
    h.wormhole_ring_dev_state = h.direct_mr_ring_dev_state = h.w2_direct_mr_ring_ds = state;
    h.wormhole_begin_op = [](int m, bool rsag, bool overlaps, Stream s) {
        call(s, "wave_begin", m, rsag, overlaps);
        return true;
    };
    h.wormhole_finish_allreduce_f32 = [=](float* d, int m, bool rsag, Stream s) {
        call(s, "wave_sum", d, m, rsag);
        return until_taken(s);
    };
    // These three first run what is meant for meanwhile, and then launch the kernels that wait and mix.
    h.wormhole_finish_fused_mhc_epilogue = [=](MIXES, bool rsag, Stream s) {
        const bool good = sent(s);
        call(s, "wave_sum_mix", GIVEN, rsag);
        return good;
    };
    h.decode_direct_mr_enabled = h.lpt_wormhole_2wave_enabled = true;
    h.direct_mr_ring_flags = ds41::comm::kRingFlagRsbalDualRail | ds41::comm::kRingFlagInlineHint;
    h.direct_mr_select_op = [flags = h.direct_mr_ring_flags](size_t n, bool bf16, Site, uint32_t& op,
                                                           uint32_t& out_flags) {
        // `ring_direct_mr_select_op`
        if (n == 0 || n > 1024u * 5120u) return false;
        op = static_cast<uint32_t>(bf16 && n >= 16384u ? ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                                                       : ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP);
        out_flags = flags;
        return true;
    };
    h.direct_mr_finish_allreduce_f32 = [=](float* d, size_t n, bool rsag, Site, Stream s) {
        call(s, "placed_sum", d, n, rsag);
        return until_taken(s);
    };
    h.direct_mr_finish_fused_mhc_epilogue = [=](MIXES, bool rsag, Site, Stream s) {
        const bool good = sent(s);
        call(s, "placed_sum_mix", GIVEN, rsag);
        return good;
    };
    h.wormhole_2wave_finish_allreduce_f32 = [=](float* d, int m, Stream s) {
        call(s, "two_waves_sum", d, m);
        return until_taken(s);
    };
    h.wormhole_2wave_finish_fused_mhc_epilogue = [=](MIXES, Stream s) {
        const bool good = sent(s);
        call(s, "two_waves_sum_mix", GIVEN);
        return good;
    };
    h.direct_mr_wait_allgather_bf16 = [](size_t n, Stream s, const void* next, size_t bytes) {
        call(s, "placed_gather_wait", n, next, bytes);
        return true;
    };
    h.direct_mr_finish_allgather_bf16 = [](__nv_bfloat16* d, size_t n, Stream s) {
        call(s, "placed_gather", d, n);
        return true;
    };
    h.set_next_l2_prefetch = [](const void* a, size_t na, const void* b, size_t nb) {
        call(nullptr, "prefetch_next", a, na, b, nb);
    };
    h.set_next_l2_prefetch_third = [](const ds41::early_work::PfSpan& span) {
        call(nullptr, "prefetch_next_third", span.ptr, span.rows, span.stride, span.head);
    };
    h.set_next_l2_post = [](uint32_t ns) { call(nullptr, "prefetch_after", ns); };
    h.join_l2_post = [](Stream s) { call(s, "prefetch_after_join"); };
    h.ar_overlap_supported = true;
    h.set_next_ar_overlap_fn = [](std::function<bool(Stream)> fn) { meanwhile = std::move(fn); };
    h.check_queued_fault = [] { return true; };
    h.check_fault = [] { call(nullptr, "check"); return true; };
    h.probe_fault = [] { call(nullptr, "probe"); return true; };
    h.check_fault_joined = [](Stream, Stream) { call(nullptr, "check_joined"); return true; };
    h.poison_ring = [] { call(nullptr, "stop"); };
    h.abort_transport = [] { call(nullptr, "abort"); };
    h.sp_prefill_enabled = h.sp_w2_overlap_enabled = h.ring_decode_ag_enabled = true;
    h.dspark_ring_graph_enabled = h.cluster_active = true;
    h.vision_roce_bcast_enabled = false;
    h.allgather_bf16 = [](const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, Stream s, uint32_t) {
        call(s, "gather_bf16", in, out, n);
        return true;
    };
    h.allgather_decode_bytes = [](const void* in, void* out, size_t bytes, Stream s) {
        call(s, "gather_small", in, out, bytes);
        return true;
    };
    h.allgather_decode_bytes_graph_capturable = true;
    h.reducescatter_f32_to_bf16 = [](const float* in, uint16_t* out, size_t n, Stream s, uint32_t) {
        call(s, "sum_scatter", in, out, n);
        return true;
    };
    h.allgather_skips_inplace_self = true;
    h.allgather_bytes = [](const void* in, void* out, size_t bytes, Stream s, uint32_t) {
        call(s, "gather", in, out, bytes);
        return true;
    };
    h.alltoall_bytes = [](const void* in, void* out, size_t bytes, Stream s, uint32_t) {
        call(s, "swap", in, out, bytes);
        return true;
    };
    h.w2_direct_mr_enabled = true;
    h.w2_direct_mr_ring_slots = ds41::comm::kGpuDirectRingSlots;
    h.w2_direct_mr_max_q_bytes = 12u << 20;
    h.w2_direct_mr_pairwise_min_bytes = ds41::comm::kGpuDirectRingPairwiseMinBytes;
    h.w2_direct_mr_reserve_tx = [](uint32_t at, size_t n, size_t from, size_t count, float* own, Stream s,
                                   uint32_t ranks) {
        call(s, "w2_reserve", at, n, from, count, own, ranks, 1);
        return true;
    };
    h.w2_direct_mr_reserve_tx_ahead = [](uint32_t at, size_t n, size_t from, size_t count, float* own, Stream s,
                                         uint32_t ranks, uint64_t ahead) {
        call(s, "w2_reserve", at, n, from, count, own, ranks, ahead);
        return true;
    };
    h.w2_direct_mr_signal_tx = [](size_t n, Stream s, uint32_t at) { call(s, "w2_send", n, at); return true; };
    h.w2_direct_mr_wait_reduce = [](const float* own, uint16_t* out, uint16_t* out_b, size_t n, int row, int columns,
                                    int from, int split,
                                    Stream s, uint64_t lag) {
        call(s, "w2_sum", own, out, out_b, n, row, columns, from, split, lag);
        return true;
    };
    h.w2_direct_mr_signal_tx_decoupled = [](size_t n, Stream s, uint32_t at, uint32_t band) {
        call(s, "w2_send_band", n, at, band);
        return true;
    };
    h.w2_direct_mr_wait_reduce_band = [](const float* own, uint16_t* out, uint16_t* out_b, size_t n, int row,
                                         int columns, int from, int split,
                                         Stream s, uint32_t band) {
        call(s, "w2_sum_band", own, out, out_b, n, row, columns, from, split, band);
        return true;
    };
    h.ring_direct_a2a_active = true;
    h.ring_direct_a2a_max_chunk_bytes = 9u << 20;
    h.alltoall_idx_q = [](const void* q, const float* w, void* q_out, float* w_out, int m, Stream s) {
        call(s, "swap_queries", q, w, q_out, w_out, m);
        return true;
    };
    h.alltoall_idx_topk = [](const int32_t* k, const int32_t* n, int32_t* k_out, int32_t* n_out, int m, Stream s) {
        call(s, "swap_found", k, n, k_out, n_out, m);
        return true;
    };
#undef MIXES
#undef GIVEN
    (void)rank;
    return h;
}

// `ExternalEngramStore::make_provider`: the rows come from disk, over the ring, into the buffer that is named.
inline ds41::runtime::EngramRuntimeProvider engram() {
    ds41::runtime::EngramRuntimeProvider p;
    p.fetch_rows = [](int layer, const int32_t*, const int32_t*, const int32_t*, int m, __nv_bfloat16* rows,
                      cudaStream_t s) {
        call(s, "engram_rows", layer, m, rows);
        return ds41::runtime::EngramFetchStatus::READY;
    };
    p.start_prefetch = [](const int32_t*, const int32_t*, const int32_t*, int m, bool split, int first) {
        call(nullptr, "engram_start", m, split, first);
        return true;
    };
    p.start_prefetch_paired = [](const int32_t*, const int32_t*, const int32_t*, int m, int pair, int first,
                                 int second) {
        call(nullptr, "engram_start_pair", m, pair, first, second);
        return true;
    };
    p.finish_prefetch = [] { call(nullptr, "engram_finish"); };
    p.arm_async_prefill_roce = [](bool async, bool l1, bool l14) { call(nullptr, "engram_arm", async, l1, l14); };
    return p;
}

}  // namespace trace
