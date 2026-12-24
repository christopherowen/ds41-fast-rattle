// Compares `rounds` with the C++ that it replaces, by way of the program `rounds_run`, or `rounds_table` of
// `mover-ring`. DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   g++ -std=c++20 -O2 -I$DS41 -I$DS41/include tests/rounds_diff.cpp -o rounds_diff && ./rounds_diff COUNT SEED
//   ./rounds_run
//
// The other side of the comparison is `GpuDirectRingProxy` itself: four of them run here, one for each rank, and a
// stand-in for the network notes what they post. First come all sizes that the engine asks for, then COUNT others, for
// ranks behind a switch, and then the same for a ring of cables.
#include "src/gpu_direct_ring.cpp"

#include <chrono>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace ds41::comm;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
void put(Words& out, uint64_t value) { out.push_back(uint32_t(value)); out.push_back(uint32_t(value >> 32)); }
[[noreturn]] void stop(const std::string& why) { fprintf(stderr, "%s\n", why.c_str()); exit(1); }

struct Post { int to; uint32_t rail; size_t from, at, bytes, flag; };
GpuDirectRingAllocator slabs[4];
GpuDirectRingControl& control(int rank) { return *slabs[rank].control_host(); }

bool cables = false;

// Notes each write, and sets its flag at the other rank. The bytes themselves don't matter here.
struct Net final : IRingTransport {
    int me = 0;
    std::vector<Post> posts;
    std::vector<uint64_t> ended[4][2];
    int rank() const noexcept override { return me; }
    int world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return 16u << 20; }
    bool exchange_round(const RingPeerTransfer*, size_t) override { return false; }
    bool supports_direct_mr() const noexcept override { return true; }
    bool is_ring4() const noexcept override { return cables; }
    bool post_direct_write_with_flag(int to, uint32_t rail, size_t from, size_t at, size_t bytes, size_t flag,
        uint64_t value, uint64_t name) override {
        posts.push_back({to, rail, from, at, bytes, flag});
        ended[to][rail].push_back(name);
        ring_host_store_release(reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(slabs[to].slab_host_ptr()) + flag),
            value);
        return true;
    }
    int poll_direct_send_cq(int to, uint32_t rail, uint64_t* names, int most) override {
        auto& list = ended[to][rail];
        const int count = std::min(most, int(list.size()));
        std::copy_n(list.begin(), count, names);
        list.erase(list.begin(), list.begin() + count);
        return count;
    }
} nets[4];
GpuDirectRingProxy proxies[4];
uint64_t seq = 0;

void start() {
    for (int r = 0; r < 4; ++r) {
        control(r).fault = 0; control(r).initial_seq = seq; control(r).gpu_seq_counter = seq;
        nets[r].me = r;
        for (auto& list : nets[r].ended) list[0].clear(), list[1].clear();
        GpuDirectRingProxyConfig config;
        config.rank = r; config.sched_fifo_prio = 0; config.initial_seq = seq; config.idle_spin_ns = 50'000'000;
        // What `ClusterMesh` sets if no switch joins the ranks.
        if (cables) config.rsbal_min_bytes = 4096;
        if (!proxies[r].start(&control(r), &nets[r], config)) stop("no proxy");
    }
}

size_t refused = 0, planned = 0, pieces = 0, late = 0;

// Where each answer begins, and what was asked.
struct Asked { size_t at; std::string what; };
std::vector<Asked> all_asked;

// What the four proxies do with a slot, in the form of the program's answer.
void ask(Words& in, Words& out, uint32_t op, uint64_t items, uint32_t width, uint32_t extra, uint32_t flags) {
    in.insert(in.end(), {0, op}); put(in, items); in.insert(in.end(), {width, extra, flags, uint32_t(cables)});
    all_asked.push_back({out.size(), "operation " + std::to_string(op) + " of " + std::to_string(items) + " times "
        + std::to_string(width) + " bytes, extra " + std::to_string(extra) + ", flags " + std::to_string(flags)
        + (cables ? ", over cables" : ", through a switch")});
    const uint32_t columns = extra >> 16;
    // Left out on purpose: operations and shapes that no default path uses, and sums of so few numbers that a rank has
    // none.
    if (op == 0 || op == 2 || op == 5 || op == 9 || op > 12 || (op == 12 && columns != 0 && columns != 2560)
        || (op == 3 && items < 16)) {
        ++refused;
        out.push_back(0);
        return;
    }
    const uint32_t waves = op == 10 || op == 11 ? 4 : op == 12 ? 2 : 1;
    uint32_t index = 0;
    // On a busy computer a proxy may wait 5 s for another one, and then gives up. That says nothing about the question.
    for (int tries = 1;; ++tries) {
        ++seq;
        index = ring_slot_index(seq, control(0).initial_seq);
        for (int r = 0; r < 4; ++r) {
            nets[r].posts.clear();
            GpuDirectRingSlot& slot = control(r).slots[index];
            slot.op = GpuDirectRingOp(op); slot.elem_count = items; slot.dtype_bytes = width; slot.reserved0 = extra;
                slot.flags = flags;
            for (auto& wave : slot.gpu_wave_ready_seq) ring_host_store_release(&wave.seq, seq);
            control(r).gpu_seq_counter = seq;
        }
        const auto begin = std::chrono::steady_clock::now();
        for (int r = 0; r < 4; ++r) ring_host_store_release(&control(r).slots[index].gpu_ready_seq, seq);
        uint32_t faults = 0;
        for (int r = 0; r < 4; ++r) while (!ring_seq_reached(proxies[r].stats().last_completed_seq, seq))
            std::this_thread::yield();
        for (int r = 0; r < 4; ++r) faults += ring_host_load_acquire_u32(&control(r).fault) != 0;
        if (faults == 0) break;
        const bool gave_up = std::chrono::steady_clock::now() - begin >= std::chrono::milliseconds(4900);
        for (auto& proxy : proxies) proxy.stop();
        start();
        if (gave_up) {
            ++late;
            if (tries == 20) stop("the original gave up 20 times for " + all_asked.back().what);
            continue;
        }
        if (faults != 4) stop("only some ranks refuse " + all_asked.back().what);
        ++refused;
        out.push_back(0);
        return;
    }
    ++planned;
    // Each flag's place in the slab says what a write is for.
    struct Role { int round, area, wave; uint32_t rail; };
    static std::map<size_t, Role> roles[3];
    if (roles[index].empty()) {
        const GpuDirectRingSlot& slot = control(0).slots[index];
        const auto offset = [&](const auto& flag) {
            const auto* slab = static_cast<const uint8_t*>(slabs[0].slab_host_ptr());
            return size_t(reinterpret_cast<const uint8_t*>(&flag) - slab);
        };
        for (int area = 0; area < 3; ++area) for (uint32_t rail = 0; rail < 2; ++rail) {
            roles[index][offset(slot.peer_rx_flag[area][rail])] = {2, area, 0, rail};
            roles[index][offset(slot.peer_rx_flag_r1[area][rail])] = {1, area, 0, rail};
            for (int wave = 0; wave < 4; ++wave) {
                roles[index][offset(slot.peer_wave_rx_flag[area][wave][rail])] = {2, area, 4 + wave, rail};
                roles[index][offset(slot.peer_wave_rx_flag_r1[area][wave][rail])] = {1, area, 4 + wave, rail};
            }
        }
    }
    const bool has_sum = op == 3 || op == 11 || op == 12;
    const GpuDirectRingSlot& slot = control(0).slots[index];
    const auto offset = [&](const uint8_t* at) {
        return size_t(at - static_cast<const uint8_t*>(slabs[0].slab_host_ptr()));
    };
    bool in_phases = false;
    for (const Post& post : nets[0].posts) in_phases = in_phases || post.bytes == 0;
    // Bytes that go around raise the flags of waves, which this operation doesn't have.
    bool circles = false;
    for (const Post& post : nets[0].posts) circles = circles
        || (waves == 1 && roles[index].count(post.flag) && roles[index].at(post.flag).wave != 0);
    out.insert(out.end(), {1, waves, in_phases, has_sum, circles});
    if (circles) {
        for (int me = 0; me < 4; ++me) for (int back = 0; back < 2; ++back) {
            int steps = 0;
            for (const Post& post : nets[me].posts) {
                if (post.bytes == 0) continue;
                const Role role = roles[index].at(post.flag);
                if (role.wave != 4 + back) continue;
                const uint32_t at = uint32_t(post.at - offset(slot.rx_buf[role.area]));
                ++pieces;
                if (role.rail == 1) {
                    // The other half of the last one.
                    if (out[out.size() - 6] != uint32_t(post.to) || out[out.size() - 5] != uint32_t(role.area)
                        || at != out[out.size() - 2] + out.back()) stop("the rails go apart");
                    out.back() += uint32_t(post.bytes);
                    continue;
                }
                uint32_t here = 0;
                size_t start = offset(slot.tx_buf);
                for (uint32_t area = 0; area < 3; ++area) if (post.from >= offset(slot.rx_buf[area])
                    && post.from < offset(slot.rx_buf[area]) + kRingSlotRxBytes) {
                    here = area + 1; start = offset(slot.rx_buf[area]);
                }
                ++steps;
                out.insert(out.end(), {uint32_t(post.to), uint32_t(role.area), here, uint32_t(post.from - start), at,
                    uint32_t(post.bytes)});
            }
            if (steps != 3) stop("rank " + std::to_string(me) + " passes on " + std::to_string(steps) + " times");
        }
        return;
    }
    for (int me = 0; me < 4; ++me) for (uint32_t wave = 0; wave < waves; ++wave)
        for (int round = has_sum ? 1 : 2; round <= 2; ++round) {
        std::vector<uint32_t> words;
        int steps = 0;
        for (const Post& post : nets[me].posts) {
            if (post.bytes == 0) continue;
            const auto role = roles[index].find(post.flag);
            if (role == roles[index].end()) stop("a write with an unknown flag");
            if (role->second.round != round || role->second.wave != int(waves == 1 ? 0 : 4 + wave)) continue;
            const size_t source = offset(has_sum && round == 2 ? slot.aux_buf : slot.tx_buf);
            const Words piece = {uint32_t(post.from - source),
                uint32_t(post.at - offset(slot.rx_buf[role->second.area])), uint32_t(post.bytes)};
            ++pieces;
            if (role->second.rail == 0) {
                ++steps;
                words.insert(words.end(), {uint32_t(post.to), uint32_t(role->second.area)});
                words.insert(words.end(), piece.begin(), piece.end());
                words.insert(words.end(), {0, 0, 0});
            } else {
                if (words.size() < 8 || words[words.size() - 8] != uint32_t(post.to)
                    || words[words.size() - 7] != uint32_t(role->second.area)) stop("the rails go apart");
                std::copy(piece.begin(), piece.end(), words.end() - 3);
            }
        }
        if (steps != 3) stop("rank " + std::to_string(me) + " has " + std::to_string(steps) + " steps");
        out.insert(out.end(), words.begin(), words.end());
    }
}

// The choices that the engine makes before it asks.
void choices(Words& in, Words& out) {
    all_asked.push_back({out.size(), "the engine's choices"});
    const uint64_t all = below(2) ? below(40'000'000) : 16'380 + below(10),
        count = below(2) ? below(3'145'729) : below(20);
    const bool rounded = below(2);
    in.push_back(1); put(in, all); put(in, count); in.push_back(rounded);
    // The whole sum decides first, and then a part that is too short for shares goes to all:
    // `ring_direct_mr_select_op`.
    const RingDispatchConfig config{true, true, 4, ~size_t(0), 16'384, true, true};
    const bool shares = select_ring_direct_mode(config, all, rounded)
        == RingDispatchMode::RING_RS_F32_AG_BF16 && count >= 16;
    out.push_back(all == 0 ? 1 : shares ? 3 : 1);

    const uint64_t most = 1 + below(below(2) ? 100 : 12'582'912),
        total = below(3) == 0 ? most * below(6) : below(most * 5), which = below(8);
    in.push_back(2); put(in, total); put(in, most); put(in, which);
    uint64_t nth = 0, from = 0;
    while (from < total && nth < which) from += most, ++nth;
    out.push_back(from < total);
    if (from < total) put(out, from), put(out, std::min(most, total - from));

    const uint64_t len = below(2) ? 524'280 + below(20) : 1 + below(12'582'912);
    in.push_back(3); put(in, len);
    out.push_back(ring_row_chunk_pipeline_2stage_allowed(2 * len, 1, len, true, kGpuDirectRingPairwiseMinBytes));

    const uint32_t me = uint32_t(below(4)), rank = uint32_t(below(4));
    in.insert(in.end(), {4, me});
    // `peer0`, `peer1`, then `s_my`, `s_peer` and `peer_q` of `hypercube_reducescatter_disjoint_bf16`.
    out.insert(out.end(), {me ^ 1, me ^ 2, me ^ 1, me ^ 3, me ^ 2});
    in.insert(in.end(), {5, me, rank});
    out.push_back(rank == me ? 3 : uint32_t(ring_peer_index(int(me), int(rank))));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const size_t count = strtoull(argv[1], nullptr, 10);
    rng.seed(strtoull(argv[2], nullptr, 10));
    setenv("DS41_RING_RSAG_THREADS", "1", 1);  // Twelve helpers that spin would only be in the way here.
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig config;
        config.rank = r; config.prefer_cu_mem_host_numa = false; config.allow_cuda_mapped_fallback = false;
        if (!slabs[r].allocate_ring_slab(config)) stop("no memory");
    }
    Words in, expected;
    // hypercube_allgather_host_small sends one rank at first, then a contiguous pair for four ranks.
    for (uint32_t ranks : {0u, 1u, 2u, 3u, 4u, 5u, UINT32_MAX}) {
        for (uint32_t me : {0u, 1u, 2u, 3u, 4u, UINT32_MAX}) {
            all_asked.push_back({expected.size(), "host exchanges of rank " + std::to_string(me)
                + " of " + std::to_string(ranks)});
            in.insert(in.end(), {6, ranks, me});
            if ((ranks != 2 && ranks != 4) || me >= ranks) {
                expected.push_back(0);
                continue;
            }
            expected.insert(expected.end(), {ranks / 2, me ^ 1, me, me ^ 1, 1});
            if (ranks == 4) {
                const uint32_t pair = me & ~1u;
                expected.insert(expected.end(), {me ^ 2, pair, pair ^ 2, 2});
            }
        }
    }
    size_t fixed = 0;
    for (const bool ring : {false, true}) {
        cables = ring;
        start();
        const size_t before = refused + planned;
        // All sizes of the engine: the hidden state and its waves, queries and keys, the experts' inputs and the
        // prompt's exchanges.
        for (uint32_t flags : {1u, 5u, 9u, 0u}) for (uint32_t rows = 1; rows <= 192; ++rows) {
            ask(in, expected, 1, 5120 * rows, 4, 0, flags); ask(in, expected, 3, 5120 * rows, 4, 0, flags);
                ask(in, expected, 7, 448 * rows, 2, 0, flags);
            ask(in, expected, 10, 5120 * rows, 4, rows, flags); ask(in, expected, 11, 5120 * rows, 4, rows, flags);
            ask(in, expected, 12, 5120 * rows, 4, rows, flags);
                ask(in, expected, 12, 5120 * rows, 4, rows + (2560 << 16), flags);
            ask(in, expected, 8, 5280 * rows, 1, 0, flags); ask(in, expected, 4, 2112 * rows, 1, 0, flags);
                ask(in, expected, 6, 5120 * rows, 4, 0, flags);
            ask(in, expected, 4, 2304 * rows, 1, 0, flags); ask(in, expected, 4, 2064 * rows, 1, 0, flags);
        }
        for (uint64_t rows = 193; 2064 * rows <= (10u << 20); ++rows) {
            ask(in, expected, 4, 2064 * rows, 1, 0, 1); ask(in, expected, 4, 2112 * rows, 1, 0, 1);
                ask(in, expected, 4, 2304 * rows, 1, 0, 1);
            if (rows <= 2400) ask(in, expected, 8, 5280 * rows, 1, 0, 1);
            if (rows <= 620) ask(in, expected, 6, 5120 * rows, 4, 0, 1);
        }
        fixed += refused + planned - before;
        for (size_t i = 0; i < count; ++i) {
            if (below(2)) { choices(in, expected); continue; }
            static const uint32_t widths[] = {4, 4, 0, 2, 1, 1, 3};
            const uint32_t op = uint32_t(below(15)), flags = uint32_t(below(4) ? 1 : 0) | uint32_t(below(4) << 2);
            uint32_t width = widths[below(7)], extra = 0;
            uint64_t items = 0;
            switch (below(6)) {
                case 0: items = below(40); break;
                case 1: items = 6130 + below(20); break;
                case 2: items = 131'060 + below(30); break;
                case 3: items = 3'145'700 + below(60); break;
                case 4: items = below(uint64_t(1) << (8 + below(18))); break;
                default: items = below(30) ? below(12'600'000) : rng() >> below(40); break;
            }
            if (op >= 10 && op <= 12) {
                const uint32_t rows = uint32_t(below(below(10) ? 200 : 65536));
                extra = rows + (op == 12 ? uint32_t(below(4) ? 2560 : below(2) ? 0 : 4096) << 16 : 0);
                items = 5120ull * rows + (below(10) ? 0 : 1);
                if (below(8)) width = 4;
            }
            ask(in, expected, op, items, width, extra, flags);
        }
        for (auto& proxy : proxies) proxy.stop();
    }

    const std::string base = "/tmp/rounds_diff." + std::to_string(getpid()),
        command = std::string(argv[3]) + " < " + base + ".in > " + base + ".out";
    FILE* file = fopen((base + ".in").c_str(), "wb");
    if (!file || fwrite(in.data(), 4, in.size(), file) != in.size() || fclose(file) != 0)
        stop("can't write the questions");
    if (system(command.c_str()) != 0) stop("the program fails");
    Words got(expected.size() + 1);
    file = fopen((base + ".out").c_str(), "rb");
    got.resize(file ? fread(got.data(), 4, got.size(), file) : 0);
    if (file) fclose(file);
    for (const char* end : {".in", ".out"}) remove((base + end).c_str());
    const size_t shorter = std::min(got.size(), expected.size());
    const size_t at = size_t(std::mismatch(got.begin(), got.begin() + long(shorter),
        expected.begin()).first - got.begin());
    if (at != shorter || got.size() != expected.size()) {
        size_t which = 0;
        while (which + 1 < all_asked.size() && all_asked[which + 1].at <= at) ++which;
        const auto word = [&](const Words& all) { return at < all.size() ? std::to_string(all[at]) : "nothing"; };
        stop("question " + std::to_string(which) + ", " + all_asked[which].what + ": word "
            + std::to_string(at - all_asked[which].at) + " is " + word(got) + ", and with the original "
            + word(expected));
    }
    printf("the same: %zu sizes of the engine and %zu other questions, %zu planned with %zu pieces, %zu refused; "
        "the original gave up %zu times because the computer was busy\n",
        fixed, 2 * count, planned, pieces, refused, late);
}
