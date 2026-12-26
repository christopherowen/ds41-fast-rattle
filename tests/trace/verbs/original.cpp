// One rank of ds41-fast's ring on the CPU, against the stand-in for libibverbs: `original RANK PORT SEED SCRIPT`.
//
// Its proxy, mesh and links are the original's files, and the exchanges between CPUs are cut out of `ClusterMesh`. Only
// what a GPU does is written here: fill a slot, ring, wait for the flags, and read. Each result is compared with plain
// arithmetic on what all ranks sent, which anybody can compute. `mover-ring/src/bin/ring_rank.rs` does the same with
// the ported ring, and the two may sit in one ring. `run.py` writes the scripts: a line is an operation and its
// numbers.
//
// Built with DS41_HAS_SPARKNET, it is a rank of a ring of cables instead, with the original's `SparknetTransport`.
#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#include "ds41_ctrl_fastpath.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_mesh3.hpp"
#include "ds41_rdma.hpp"
#include "ds41_ring4_opt.hpp"
#include "ds41_ring4_paired_rs.hpp"

#include "few_types.hpp"
#ifdef DS41_HAS_SPARKNET
#include "ds41_sparknet_transport.cuh"
#endif
struct StepProfileStats {
    bool enabled = false; double allreduce_roce_ms = 0;
    static double ms_since(std::chrono::steady_clock::time_point) { return 0; }
};
struct Workers {
    template <typename F> void parallel_for(size_t count, size_t grain, F&& f) {
        for (size_t at = 0; at < count; at += grain) f(at, std::min(count, at + grain));
    }
};
#define DS41_CUT_HELPERS
#include "mesh.inc"
#undef DS41_CUT_HELPERS

using namespace ds41::comm;

struct Mesh {
    static constexpr size_t kRoceBufBytes = 16u * 1024u * 1024u;
    int rank_ = 0, world_size_ = 4, rank0_ctrl_fd_ = -1;
    std::array<int, 4> worker_ctrl_fds_{-1, -1, -1, -1};
    std::array<std::unique_ptr<DualRailRoceLink>, 4> peer_links_;
    std::unique_ptr<DualRailRoceLink> aux_peer_link_;  // Only two ranks have one.
    GpuDirectRingAllocator ring_alloc_;
    RdmaDirect4MeshT<DualRailRoceLink> ring_mesh_;
#ifdef DS41_HAS_SPARKNET
    ds41::sparknet_bridge::SparknetTransport sparknet_;
#endif
    GpuDirectRingProxy ring_proxy_;
    Workers ar_pool_;
    StepProfileStats* prof_ = nullptr;
    bool poisoned_ = false, rsbal_enabled_ = true, ring_prefill_ag_enabled_ = true, ctrl_spin_enabled_ = false;
    int ctrl_spin_us_ = 0;
    size_t ring_rsbal_min_bytes_ = kGpuDirectRingRsbalMinBytes, roce_chunk_bytes_ = 12u * 1024u * 1024u;
    size_t ring_pairwise_min_bytes_ = kGpuDirectRingPairwiseMinBytes, cdfp16_rs_min_elems_ = 0;
    uint32_t engram_seq_ = 0x70000000u;
    bool drain_legacy_qp_gpu_reads() { return check_ring_fault(false); }
    bool retire_ar_gpu_read() { return true; }
    // Only three ranks ask for these two.
    std::pair<DualRailRoceLink*, DualRailRoceLink*> ring3_links() const { return {}; }
    bool ring3_exchange(DualRailRoceLink&, DualRailRoceLink&, size_t, uint32_t) { return false; }
    bool check_ring_fault(bool) { return ring_host_load_acquire_u32(&ring_alloc_.control_host()->fault) == 0u; }
#include "mesh.inc"
};

namespace {

uint64_t g_seed = 0;
int g_rank = 0;
char g_doing[100] = "the start";
[[noreturn]] void stop(const char* what, int code) {
    printf("rank %d stops: %s (%s)\n", g_rank, what, g_doing); fflush(stdout); exit(code);
}

// What everybody knows everybody sends: a number for each rank, operation and place.
uint64_t mix(uint64_t op, uint64_t rank, uint64_t at) {
    uint64_t z = g_seed * 0x9E3779B97F4A7C15ull + op * 0xD1B54A32D192ED03ull + rank * 0x8CB92BA72F3D8DD7ull
        + at * 0xA0761D6478BD642Full;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
// Mostly numbers of like size, so that the order of a sum matters. Now and then nothing, a huge one, or no number.
float real(uint64_t op, uint64_t rank, uint64_t at) {
    const uint64_t z = mix(op, rank, at);
    uint32_t bits = uint32_t(z & 0x807FFFFFu) | (uint32_t(118 + (z >> 40) % 12) << 23);
    if ((z >> 52) == 0) bits = 0; else if ((z >> 52) == 1) bits = 0x7F000000u | uint32_t(z & 0x80000000u);
        else if ((z >> 52) == 2) bits = 0x7F800000u;
    float value;
    memcpy(&value, &bits, 4);
    return value;
}
uint16_t rounded(uint64_t op, uint64_t at) {
    const float sum = (real(op, 0, at) + real(op, 1, at)) + (real(op, 2, at) + real(op, 3, at));
    uint32_t bits;
    memcpy(&bits, &sum, 4);
    if (sum != sum) return 0x7FFF;
    return uint16_t((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

struct Pending { uint64_t number, seq; uint32_t op; uint64_t count; uint32_t width, extra; };

struct Gpu {
    GpuDirectRingControl* control;
    bool cables = false;
    std::deque<Pending> pending;
    uint64_t waves_order = 1;
    std::deque<Pending> spent{};

    GpuDirectRingSlot& slot(uint64_t seq) { return control->slots[(seq - 1) % 3]; }
    bool fault() { return ring_host_load_acquire_u32(&control->fault) != 0; }
    template <typename F> void until(const char* what, F&& ready) {
        const auto start = std::chrono::steady_clock::now();
        while (!ready()) {
            if (fault()) {
                char text[80]; snprintf(text, sizeof text, "fault %u", ring_host_load_acquire_u32(&control->fault));
                stop(text, 3);
            }
            // A kernel that has waited too long raises the fault too.
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) {
                ring_host_or_release_u32(&control->fault, kRingStatusTimeout); stop(what, 3);
            }
            spoil();
            std::this_thread::yield();
        }
    }
    // Once a slot's writes have ended, the next kernels may fill it. So whatever is there must not matter any more.
    void spoil() {
        for (size_t left = spent.size(); left > 0; --left) {
            const Pending p = spent.front(); spent.pop_front();
            GpuDirectRingSlot& s = slot(p.seq);
            if (!reached(&s.send_done_seq, p.seq)) { spent.push_back(p); continue; }
            const uint64_t each = p.op == 4 ? 4 * p.width : p.op == 6 ? 12 : p.op == 7 ? 2 : p.op == 8 ? 1 : 4;
            memset(s.tx_buf, 0xEE, p.count * each);
            const uint64_t quarter = p.count / 16 * 4;
            if (p.op == 3) memset(s.aux_buf, 0xEE, 2 * (g_rank == 3 ? p.count - 3 * quarter : quarter));
            if (p.op >= 11) memset(s.aux_buf, 0xEE, p.count / 2);
        }
    }
    static bool reached(uint64_t* flag, uint64_t seq) { return int64_t(ring_host_load_acquire(flag) - seq) >= 0; }

    void fill_reals(uint8_t* to, uint64_t number, uint64_t from, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            const float v = real(number, uint64_t(g_rank), from + i); memcpy(to + 4 * i, &v, 4);
        }
    }
    static uint8_t byte(uint64_t number, uint64_t rank, uint64_t at) {
        return uint8_t(mix(number, rank, at / 8) >> (8 * (at % 8)));
    }
    void fill_bytes(uint8_t* to, uint64_t number, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) to[i] = byte(number, uint64_t(g_rank), i);
    }
    void same_bytes(const uint8_t* got, uint64_t number, uint64_t rank, uint64_t from, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) if (got[i] != byte(number, rank, from + i)) stop("wrong bytes", 5);
    }
    void same_reals(const uint8_t* got, uint64_t number, uint64_t rank, uint64_t from, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            const float v = real(number, rank, from + i); if (memcmp(got + 4 * i, &v, 4) != 0) stop("wrong numbers", 5);
        }
    }
    void same_sums(const uint8_t* got, uint64_t number, uint64_t from, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            const uint16_t v = rounded(number, from + i); if (memcmp(got + 2 * i, &v, 2) != 0) stop("wrong sums", 5);
        }
    }

    void begin(uint64_t number, uint32_t op, uint64_t count, uint32_t width, uint32_t extra, uint32_t flags) {
        const uint64_t seq = control->gpu_seq_counter + 1;
        GpuDirectRingSlot& s = slot(seq);
        snprintf(g_doing, sizeof g_doing, "begins line %lu, operation %lu", number, seq);
        if (seq > 3) { until("no place", [&] { return reached(&s.send_done_seq, seq - 3); }); spoil(); }
        control->gpu_seq_counter = seq;
        s.op = GpuDirectRingOp(op); s.flags = flags; s.elem_count = count; s.dtype_bytes = width; s.reserved0 = extra;
        const uint64_t quarter = count / 16 * 4;
        // `ring4_paired_rs_flags`
        const bool pairs = cables && op == 6 && ring4_paired_rs_eligible(count, kGpuDirectRingPairwiseMinBytes);
        if (pairs) s.flags |= kRingFlagRing4Paired;
        if (op == 1 || op == 3) fill_reals(s.tx_buf, number, 0, count);
        else if (op == 4) fill_bytes(s.tx_buf, number, 4 * count * width);
        else if (op == 6) for (uint64_t k = 0; k < 3; ++k)
            fill_reals(s.tx_buf + 4 * k * count, number, (uint64_t(g_rank) ^ (k + 1)) * count, count);
        else if (op == 7) fill_bytes(s.tx_buf, number, 2 * count);
        else if (op == 8) fill_bytes(s.tx_buf, number, count);
        (void)quarter;
        ring_host_store_release(&s.gpu_ready_seq, seq);
        if (pairs && !ring4_host_paired_forward(control, seq, 20000u)) stop("no pairs", 3);
        if (op >= 10) {
            const uint32_t waves = op == 12 ? 2 : 4;
            uint32_t order[4] = {0, 1, 2, 3};
            for (uint32_t i = waves - 1; i > 0; --i) {
                waves_order = waves_order * 6364136223846793005ull + 1442695040888963407ull;
                std::swap(order[i], order[(waves_order >> 33) % (i + 1)]);
            }
            for (uint32_t i = 0; i < waves; ++i) {
                const uint64_t each = count / waves;
                fill_reals(s.tx_buf + 4 * order[i] * each, number, order[i] * each, each);
                ring_host_store_release(&s.gpu_wave_ready_seq[order[i]].seq, seq);
            }
        }
        pending.push_back({number, seq, op, count, width, extra});
    }

    void finish() {
        const Pending p = pending.front();
        pending.pop_front();
        snprintf(g_doing, sizeof g_doing, "waits for line %lu, operation %lu", p.number, p.seq);
        GpuDirectRingSlot& s = slot(p.seq);
        const uint32_t waves = p.op < 10 ? 1 : p.op == 12 ? 2 : 4;
        const uint64_t quarter = p.count / 16 * 4, each = p.count / waves;
        const bool sums = p.op == 3 || p.op >= 11;
        for (uint32_t w = 0; w < waves; ++w) {
            if (sums) until("no sums", [&] {
                return reached(p.op == 3 ? &s.local_aux_ready_seq : &s.local_wave_aux_ready_seq[w].seq, p.seq);
            });
            for (int from = 0; from < 4; ++from) {
                const int area = (from ^ g_rank) - 1;
                uint64_t bytes = 0;
                switch (p.op) {
                    case 1: case 6: bytes = 4 * p.count; break;
                    case 3: bytes = 2 * (from == 3 ? p.count - 3 * quarter : quarter); break;
                    case 4: bytes = p.count * p.width; break;
                    case 7: bytes = 2 * p.count; break;
                    case 8: bytes = p.count; break;
                    case 10: bytes = 4 * each; break;
                    default: bytes = each / 2; break;
                }
                if (area >= 0) until("nothing came", [&] {
                    auto& flags = p.op < 10 ? s.peer_rx_flag[area] : s.peer_wave_rx_flag[area][w];
                    return reached(&flags[0].seq, p.seq)
                        && ((s.flags & 1u) == 0 || bytes < control->rsbal_min_bytes || reached(&flags[1].seq, p.seq));
                });
                const uint8_t* got = area < 0 ? s.aux_buf : s.rx_buf[area];
                const uint64_t who = uint64_t(from), me = uint64_t(g_rank);
                if (sums) same_sums(got + (p.op == 3 ? 0 : w * bytes), p.number,
                    p.op == 3 ? who * quarter : w * each + who * each / 4, bytes / 2);
                else if (area < 0) continue;
                else if (p.op == 1) same_reals(got, p.number, who, 0, p.count);
                else if (p.op == 4) same_bytes(got, p.number, who, me * bytes, bytes);
                else if (p.op == 6 && (s.flags & kRingFlagRing4Paired) != 0) {
                    // Its own rank's numbers for the opposite rank went into a sum.
                    if (area == 0) same_reals(got, p.number, who, me * p.count, p.count);
                    if (from != 3 && !(g_rank == 3 && from == 2)) continue;
                    // All that this one adds up is there now.
                    for (int other = 0; other < 3; ++other) until("nothing came", [&] {
                        return reached(&s.peer_rx_flag[other][0].seq, p.seq) && ((s.flags & 1u) == 0
                            || bytes < control->rsbal_min_bytes || reached(&s.peer_rx_flag[other][1].seq, p.seq));
                    });
                    std::vector<float> own(p.count);
                    std::vector<uint16_t> sums_of(p.count);
                    fill_reals(reinterpret_cast<uint8_t*>(own.data()), p.number, me * p.count, p.count);
                    ring4_host_paired_reduce(s, g_rank, own.data(), sums_of.data(), nullptr, p.count);
                    for (uint64_t i = 0; i < p.count; ++i) {
                        const uint16_t v = rounded(p.number, me * p.count + i), sum = sums_of[i];
                        // The original keeps the bits of what isn't a number, and `rounded` doesn't.
                        if (sum != v && !((sum & 0x7FFF) > 0x7F80 && v == 0x7FFF)) stop("wrong sums in pairs", 5);
                    }
                }
                else if (p.op == 6) same_reals(got, p.number, who, me * p.count, p.count);
                else if (cables && p.op == 8 && (s.flags & kRingFlagSwaBoundary) != 0
                    && !ds41::ring4_opt::swa_boundary_needed(g_rank, from)) continue;
                else if (p.op == 10) same_reals(got + w * bytes, p.number, who, w * each, each);
                else same_bytes(got, p.number, who, 0, bytes);
            }
        }
        if (fault()) stop("fault", 3);
        spent.push_back(p);
        spoil();
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    g_rank = atoi(argv[1]);
    const int port = atoi(argv[2]);
    g_seed = strtoull(argv[3], nullptr, 10);
    std::ifstream script(argv[4]);

    Mesh mesh;
    mesh.rank_ = g_rank;
    std::vector<PeerEndpoint> peers(4, PeerEndpoint{"127.0.0.1", port});
#ifdef DS41_HAS_SPARKNET
    // The part of `connect` for `sparknet_requested`.
    if (!mesh.connect_control_sockets(g_rank, 4, peers, port, 43, CtrlTransport::Sparknet)) stop("no control sockets", 3);
    GpuDirectRingSlabConfig slab;
    slab.rank = g_rank; slab.prefer_cu_mem_host_numa = false; slab.allow_cuda_mapped_fallback = false;
    if (!mesh.ring_alloc_.allocate_ring_slab(slab)) stop("no slab", 3);
    const auto share = [&](const void* mine, void* all, size_t bytes) {
        auto* to = static_cast<uint8_t*>(all);
        return star_allgather_deadline(g_rank, 4, mesh.rank0_ctrl_fd_, mesh.worker_ctrl_fds_.data(), mine, to, bytes,
            std::chrono::steady_clock::now() + std::chrono::seconds(kSparknetStartupExchangeSec));
    };
    std::string why;
    if (!mesh.sparknet_.init(g_rank, 4, mesh.ring_alloc_.slab_host_ptr(), mesh.ring_alloc_.slab_bytes(), share, why))
        stop(why.c_str(), 3);
    if (!mesh.control_ready_barrier()) stop("not all are ready", 3);
    if (mesh.sparknet_.ring4()) mesh.ring_rsbal_min_bytes_ = 4096;
    if (!mesh.exchange_and_agree_wire_thresholds()) stop("no agreement", 3);
    IRingTransport* const ring = mesh.sparknet_.ring_mesh();
#else
    if (!mesh.connect_control_sockets(g_rank, 4, peers, port, 43, CtrlTransport::Roce)) stop("no control sockets", 3);
    for (int a = 0; a < 4; ++a) for (int b = a + 1; b < 4; ++b) {
        if (a != g_rank && b != g_rank) continue;
        DualRailConfig config;
        config.local_ip = config.peer_ip = "127.0.0.1";
        config.tcp_port = port + a * 4 + b;
        config.is_server = g_rank == a;
        config.buf_bytes = Mesh::kRoceBufBytes;
        config.stripe_threshold = mesh.ring_rsbal_min_bytes_;
        auto link = std::make_unique<DualRailRoceLink>();
        bool linked = false;
        for (int i = 0; i < (config.is_server ? 1 : 20) && !linked; ++i) {
            linked = link->connect(config); if (!linked) usleep(100000);
        }
        if (!linked) stop("no link", 3);
        mesh.peer_links_[size_t(a ^ b ^ g_rank)] = std::move(link);
    }
    if (!mesh.control_ready_barrier()) stop("not all are ready", 3);
    GpuDirectRingSlabConfig slab;
    slab.rank = g_rank; slab.prefer_cu_mem_host_numa = false; slab.allow_cuda_mapped_fallback = false;
    if (!mesh.ring_alloc_.allocate_ring_slab(slab)) stop("no slab", 3);
    bool bound = false;
    if (!mesh.exchange_and_bind_direct_slabs(true, bound) || !bound) stop("slabs aren't bound", 3);
    if (!mesh.exchange_and_agree_wire_thresholds()) stop("no agreement", 3);
    if (!mesh.ring_mesh_.init(g_rank, mesh.peer_links_[size_t(g_rank ^ 1)].get(),
        mesh.peer_links_[size_t(g_rank ^ 2)].get(), mesh.peer_links_[size_t(g_rank ^ 3)].get())) stop("no mesh", 3);
    mesh.ring_mesh_.set_direct_mr_enabled(true);
    IRingTransport* const ring = &mesh.ring_mesh_;
#endif
    GpuDirectRingProxyConfig config;
    config.rank = g_rank; config.sched_fifo_prio = 0; config.idle_spin_ns = kGpuDirectRingEngineIdleSpinNs;
    config.rsbal_min_bytes = mesh.ring_rsbal_min_bytes_; config.pairwise_min_bytes = mesh.ring_pairwise_min_bytes_;
    // As in `connect`: what a ring of cables does by default, or what the variables say.
    const ds41::ring4_opt::Options options = ds41::ring4_opt::from_env(ring->is_ring4());
    config.ring4_bf16_ag_min_bytes = options.bf16_ag_min_bytes;
    config.ring4_decode_ar_min_bytes = options.decode_ar_min_bytes;
    config.ring4_wormhole_paired_rs = options.wormhole_paired_rs;
    const Ring4AgConfig around = ring4_ag_config(ring->is_ring4(), nullptr, nullptr, nullptr);
    config.ring4_ag_min_bytes = around.min_bytes; config.ring4_ag_wave_bytes = around.wave_bytes;
    if (!mesh.ring_proxy_.start(mesh.ring_alloc_.control_host(), ring, config)) stop("no proxy", 3);

    Gpu gpu{mesh.ring_alloc_.control_host(), ring->is_ring4(), {}, g_seed};
    std::string line;
    uint64_t number = 0;
    uint32_t vote = 0;
    while (std::getline(script, line)) {
        std::istringstream words(line);
        std::string what;
        uint64_t n[6]{};
        words >> what;
        for (auto& value : n) words >> value;
        ++number;
        while (gpu.pending.size() > (what == "gpu" ? n[5] : 0)) gpu.finish();
        snprintf(g_doing, sizeof g_doing, "line %lu", number);
        if (what == "gpu") {
            gpu.begin(number, uint32_t(n[0]), n[1], uint32_t(n[2]), uint32_t(n[3]), uint32_t(n[4])); continue;
        }
        if (what == "gather" || what == "scatter") {
            // Each block of 64 numbers belongs to one rank. All others have nothing there.
            std::vector<uint16_t> all(n[0]);
            for (uint64_t i = 0; i < n[0]; ++i) all[i] = mix(number, 9, i / 64)
                % 4 == uint64_t(g_rank) ? uint16_t(mix(number, 5, i)) : 0;
            auto* data = reinterpret_cast<__nv_bfloat16*>(all.data());
            if (!(what == "gather" ? mesh.hypercube_gather_disjoint_bf16(data, n[0])
                : mesh.hypercube_reducescatter_disjoint_bf16(data, n[0]))) stop("no gather", 3);
            const uint64_t from = what == "gather" ? 0 : uint64_t(g_rank) * (n[0] / 4),
                to = what == "gather" ? n[0] : from + n[0] / 4;
            for (uint64_t i = from; i < to; ++i) if (all[i] != uint16_t(mix(number, 5, i))) stop("wrong gather", 5);
        } else if (what == "sparse") {
            std::array<std::vector<uint8_t>, 4> out;
            auto count = [&](uint64_t from, uint64_t to) {
                return mix(number, from, to) % 5 == 0 ? 0 : mix(number, from, to + 4) % (n[0] + 1);
            };
            for (uint64_t to = 0; to < 4; ++to) if (to != uint64_t(g_rank)) {
                out[to].resize(268 * count(uint64_t(g_rank), to));
                for (size_t i = 0; i < out[to].size(); ++i)
                    out[to][i] = Gpu::byte(number + (to << 32), uint64_t(g_rank), i);
            }
            uint64_t seen[4]{}, phase = 1, total = 0;
            const bool ok = mesh.exchange_engram_sparse_a2a_268b(out, n[0], [&](const uint8_t* got, size_t entries) {
#ifdef DS41_HAS_SPARKNET
                // Here each rank from 0 on gives something in turn, and at most a quarter of 32 MiB.
                static uint64_t line = 0, turn = 0;
                if (line != number) { line = number; turn = 0; }
                const auto is_done = [&] {
                    const uint64_t from = turn % 4, before = turn / 4 * ((8u << 20) / 268);
                    phase = from ^ uint64_t(g_rank);
                    return phase == 0 || count(from, uint64_t(g_rank)) <= before;
                };
                while (is_done()) ++turn;
                ++turn;
#else
                while (seen[phase] == count(uint64_t(g_rank) ^ phase, uint64_t(g_rank))) ++phase;
#endif
                gpu.same_bytes(got, number + (uint64_t(g_rank) << 32), uint64_t(g_rank) ^ phase, 268 * seen[phase],
                    268 * entries);
                seen[phase] += entries;
                return true;
            }, &total);
            if (!ok) stop("no sparse exchange", 3);
            for (uint64_t k = 1; k < 4; ++k) if (seen[k] != count(uint64_t(g_rank) ^ k, uint64_t(g_rank)))
                stop("sparse entries are missing", 5);
        } else if (what == "compact") {
            std::vector<uint8_t> mine, all(264 * n[0]);
            for (uint64_t i = 0; i < n[0]; ++i) if (mix(number, 9, i) % n[1] == uint64_t(g_rank)) {
                uint8_t entry[268];
                ds41::engram_dpf::write_decode_compact_entry(entry, uint32_t(i), entry + 4);
                for (int b = 0; b < 264; ++b) entry[4 + b] = Gpu::byte(number, 5, 264 * i + uint64_t(b));
                mine.insert(mine.end(), entry, entry + 268);
            }
            if (!mesh.hypercube_allgather_compact_268b(mine.data(), mine.size() / 268, n[0], all.data()))
                stop("no compact exchange", 3);
            gpu.same_bytes(all.data(), number, 5, 0, all.size());
        } else if (what == "best") {
            std::vector<ds41::runtime::DistributedArgmaxCandidate> best(n[0]);
            auto candidate = [&](uint64_t rank, uint64_t i) {
                ds41::runtime::DistributedArgmaxCandidate c; c.score = double(mix(number, rank, i) % 3);
                c.token_id = int32_t(rank * 1000 + mix(number, rank + 4, i) % 1000); return c;
            };
            for (uint64_t i = 0; i < n[0]; ++i) best[i] = candidate(uint64_t(g_rank), i);
            if (!mesh.hypercube_allreduce_argmax(best.data(), int(n[0]), uint32_t(number))) stop("no best", 3);
            for (uint64_t i = 0; i < n[0]; ++i) for (uint64_t r = 0; r < 4; ++r) {
                const auto c = candidate(r, i);
                if (c.score > best[i].score || (c.score == best[i].score && c.token_id < best[i].token_id))
                    stop("wrong best", 5);
            }
        } else if (what == "small") {
            std::vector<uint8_t> mine(n[0]), all(4 * n[0]);
            gpu.fill_bytes(mine.data(), number, n[0]);
            if (!mesh.hypercube_allgather_host_small(mine.data(), all.data(), n[0], ++vote))
                stop("no small exchange", 3);
            for (uint64_t r = 0; r < 4; ++r) gpu.same_bytes(all.data() + r * n[0], number, r, 0, n[0]);
        } else if (what == "message") {
            // Rank 0 tells the others something over the queue pair for messages.
            const uint32_t seq = uint32_t(n[1]);
            std::vector<uint8_t> text(n[0]);
            for (uint64_t i = 0; i < n[0]; ++i) text[i] = Gpu::byte(number, 0, i);
#ifdef DS41_HAS_SPARKNET
            const auto send = [&](int r) { return mesh.sparknet_.post_ctrl_send(r, text.data(), n[0], seq); };
            const auto sent = [&](int r) { return mesh.sparknet_.wait_ctrl_send(r, seq, 5000); };
            const auto take = [&](const uint8_t** got, size_t* bytes) {
                return mesh.sparknet_.try_poll_ctrl_recv(seq, got, bytes);
            };
#else
            const auto send = [&](int r) {
                return mesh.peer_links_[size_t(r)]->post_ctrl_send(text.data(), n[0], seq);
            };
            const auto sent = [&](int r) { return mesh.peer_links_[size_t(r)]->wait_ctrl_send(seq); };
            const auto take = [&](const uint8_t** got, size_t* bytes) {
                return mesh.peer_links_[0]->try_poll_ctrl_recv(seq, got, bytes);
            };
#endif
            if (g_rank == 0) {
                for (int r = 1; r < 4; ++r) { if (!send(r)) stop("no message", 3); }
                for (int r = 1; r < 4; ++r) { if (!sent(r)) stop("no message", 3); }
            } else {
                const uint8_t* got = nullptr;
                size_t bytes = 0;
                gpu.until("no message came", [&] {
                    const int r = take(&got, &bytes);
                    if (r < 0) stop("a bad message", 3);
                    return r > 0;
                });
                if (bytes != n[0] || memcmp(got, text.data(), bytes) != 0) stop("a wrong message", 5);
            }
        } else stop("unknown line", 2);
    }
    while (!gpu.pending.empty()) gpu.finish();
    uint64_t mine = 1, all[4]{};
    if (!mesh.hypercube_allgather_host_small(&mine, all, 8, ++vote)) stop("no last vote", 3);
    if (!mesh.ring_proxy_.wait_direct_sends_drained()) stop("sends are left", 3);
    if (!mesh.control_ready_barrier()) stop("no last barrier", 3);
    const auto stats = mesh.ring_proxy_.stats();
    mesh.ring_proxy_.stop();
#ifdef DS41_HAS_SPARKNET
    mesh.sparknet_.shutdown();
#endif
    for (auto& link : mesh.peer_links_) if (link) { link->disconnect(); link.reset(); }
    mesh.ring_alloc_.release();
    printf("rank %d: %lu lines, %lu operations, %lu writes, all as computed\n", g_rank, number, stats.ops_completed,
        stats.direct_sends_posted);
    return 0;
}
