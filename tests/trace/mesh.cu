// The hooks of ds41-fast's own `ClusterMesh`, for the traced original with RING=1: what they ask of CUDA, with no other
// ranks. No kernel runs here, so nobody rings the bell of the thread that would send something.
//
// With SparkNet's header it is the ring of cables, and then all four ranks run at once: SparkNet connects them, through
// the stand-in for libibverbs. DS41_SPARKNET_MAP has the map, and in the folder TRACE_RING they exchange their cards.
//
// `mesh.inc` is `src/ds41_engine.cu` up to `06_cluster_mesh.cuh`.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#define private public
#include "mesh.inc"
} // namespace
#undef private
#include "recorder.hpp"

#if DS41_HAS_SPARKNET
// What `tcp_allgather` does over the sockets of the ranks, with files.
static bool exchange(int rank, const void* own, void* all, size_t bytes) {
    static int turn = 0;
    const std::string folder = std::string(std::getenv("TRACE_RING")) + "/cpp." + std::to_string(turn++) + ".";
    const std::string mine = folder + std::to_string(rank);
    std::ofstream(mine + ".part", std::ios::binary).write(static_cast<const char*>(own), std::streamsize(bytes));
    if (std::rename((mine + ".part").c_str(), mine.c_str()) != 0) return false;
    for (int r = 0; r < 4; ++r) {
        for (int wait = 0;; ++wait) {
            std::ifstream file(folder + std::to_string(r), std::ios::binary);
            if (file && file.read(static_cast<char*>(all) + size_t(r) * bytes, std::streamsize(bytes))) break;
            if (wait == 60000) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    return true;
}
#endif

static ClusterMesh* the_mesh;

// What `14_c_api.cuh` tells the ring as soon as the runtime has made its streams. Kernels beside this one get fewer
// blocks.
void real_ring_stream(cudaStream_t stream) { the_mesh->set_main_stream(stream); }

ds41::runtime::Tp4CommHooks real_ring(int rank) {
    // It stays, since its end waits for a thread that isn't there.
    auto& mesh = *(the_mesh = new ClusterMesh);
    const auto need = [](bool good, const char* what) {
        if (good) return;
        std::fprintf(stderr, "mesh: %s failed\n", what);
        std::exit(1);
    };
    // Without addresses this fails, after it has taken the settings as they are for four ranks.
    need(!mesh.init(rank, 4, ds41::kNumLayers, "", ""), "init without addresses");
    // As its fourth step does.
    ds41::comm::GpuDirectRingSlabConfig slab{};
    slab.rank = rank;
    slab.world_size = 4;
    slab.slot_tx_bytes = ds41::comm::kRingSlotTxBytes;
    slab.slot_rx_bytes = ds41::comm::kRingSlotRxBytes;
    slab.slot_aux_bytes = ds41::comm::kRingSlotAuxBytes;
    slab.prefer_cu_mem_host_numa = slab.allow_cuda_mapped_fallback = true;
    slab.allow_posix_fallback = false;
    need(mesh.ring_alloc_.allocate_ring_slab(slab), "allocate_ring_slab");
    trace_name(mesh.ring_alloc_.control_dev(), "ring_control");
    trace_name(mesh.ring_alloc_.dev_state(), "ring_state");
    mesh.ring_slot_max_elems_ = std::min(slab.slot_tx_bytes, slab.slot_rx_bytes) / sizeof(float);
#if DS41_HAS_SPARKNET
    std::string why;
    const auto others = [rank](const void* own, void* all, size_t bytes) { return exchange(rank, own, all, bytes); };
    const bool connected = mesh.sparknet_.init(rank, 4, mesh.ring_alloc_.slab_host_ptr(), mesh.ring_alloc_.slab_bytes(),
                                               others, why);
    if (!connected) std::fprintf(stderr, "mesh: %s\n", why.c_str());
    need(connected && mesh.sparknet_ring4(), "SparknetTransport::init");
    mesh.ring_rsbal_min_bytes_ = 4096u;
    // What `init` does next: the shorter routes, as they are without any settings.
    mesh.read_ring4_ag_env();
    mesh.ring4_opt_ = ds41::ring4_opt::from_env(true);
    mesh.ring4_paired_rs_enabled_ = ds41::comm::ring4_paired_rs_requested(std::getenv(ds41::comm::kRing4PairedRsEnv));
    need(mesh.ring4_opt_.sparse_swa && mesh.ring4_ag_.arrival_unpack && mesh.ring4_paired_rs_enabled_, "the routes");
#endif
    mesh.ring_proxy_.cfg_.pairwise_min_bytes = mesh.ring_pairwise_min_bytes_;
    mesh.ring_proxy_.direct_mr_used_atomic_ = true;
    mesh.ring_proxy_.running_ = true;
    mesh.connected_ = true;
    auto hooks = mesh.make_comm_hooks();
    need(hooks.is_graph_capturable && hooks.wormhole_roce_enabled && hooks.w2_direct_mr_enabled &&
         hooks.direct_mr_wait_allgather_bf16 && hooks.set_next_l2_post, "make_comm_hooks");
    trace_name(mesh.d_l2_post_cursor_, "d_l2_post_cursor");
    trace_name_stream(mesh.s_l2_post_, "s_l2_post");
    trace_name_event(mesh.ev_l2_post_fork_, "ev_l2_post_fork");
    trace_name_event(mesh.ev_l2_post_join_, "ev_l2_post_join");
    return hooks;
}
