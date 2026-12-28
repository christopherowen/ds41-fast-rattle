// Runs the original's `Tp4Runtime` with stand-ins for CUDA and the other ranks, and writes down what it asks of them:
// original PACK TRACE
//
// The calls and their order are those of the engine: `ds41_engine_create` (14_c_api.cuh) for the start, and
// `ds41_worker_step` (11_worker_step.cuh) for the work.
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
// The names of the buffers are private.
#define private public
#if __has_include("ds41_digests.hpp")
#include "ds41_digests.hpp"
#endif
#include "ds41_glp.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_page_kinds.hpp"
#include "ds41_tp4_runtime.hpp"
#include "ds41_vmm_loader.hpp"
#include "ds41_z2b_runtime_bridge.cuh"
#include "vision/ds41_vision.hpp"
#undef private
#include "hooks.hpp"

using namespace ds41;
using namespace ds41::runtime;

// The runtime reads how much memory is free, and keeps some. It shall see a Spark, whatever this machine has.
static const char* memory() {
    static const std::string path = [] {
        const char* name = std::getenv("TRACE_MEMINFO");
        return std::string(name ? name : "/proc/meminfo");
    }();
    return path.c_str();
}
extern "C" int open(const char* path, int flags, ...) {
    static const auto next = reinterpret_cast<int (*)(const char*, int, ...)>(dlsym(RTLD_NEXT, "open"));
    va_list list;
    va_start(list, flags);
    const int mode = flags & O_CREAT ? va_arg(list, int) : 0;
    va_end(list);
    return next(std::strcmp(path, "/proc/meminfo") ? path : memory(), flags, mode);
}
extern "C" FILE* fopen(const char* path, const char* mode) {
    static const auto next = reinterpret_cast<FILE* (*)(const char*, const char*)>(dlsym(RTLD_NEXT, "fopen"));
    return next(std::strcmp(path, "/proc/meminfo") ? path : memory(), mode);
}

// With `mesh.cu` the hooks that work on a stream are those of ds41-fast. The others ask the hosts of the other ranks.
Tp4CommHooks real_ring(int rank) __attribute__((weak));
void real_ring_stream(cudaStream_t stream) __attribute__((weak));
static Tp4CommHooks with_ring(Tp4CommHooks hooks, int rank) {
    if (!real_ring) return hooks;
    auto real = real_ring(rank);
    real.allreduce_argmax = hooks.allreduce_argmax;
    real.allgather_host_small = hooks.allgather_host_small;
    real.vote_bool = hooks.vote_bool;
    real.check_queued_fault = hooks.check_queued_fault;
    real.check_fault = hooks.check_fault;
    real.probe_fault = hooks.probe_fault;
    real.check_fault_joined = hooks.check_fault_joined;
    real.poison_ring = hooks.poison_ring;
    real.abort_transport = hooks.abort_transport;
    return real;
}

static Ds41Tp4Runtime rt;
static std::string error;
static pack::PackVmmLoader loader;
// In `vision.cu`.
namespace ds41::vision { bool make_room(VisionEncoder1214& encoder, VisionGrid1214 grid, std::string* error); }

static void name_all() {
    auto& pool = rt.kv_pool_;
    if (rt.z2b_bridge_) {
        const auto slots = [](const auto& layers, const std::string& p) {
            for (size_t i = 0; i < layers.size(); ++i) {
                const std::string l = p + std::to_string(i) + ".";
                const auto name = [&](const auto& slot, const char* text) {
                    trace_name(slot.dev.d_blob, strdup((l + text).c_str()));
                };
                name(layers[i].wo_b, "attn.wo_b.z2b"); name(layers[i].wq_b, "attn.wq_b.z2b"); name(layers[i].wo_a,
                    "attn.wo_a.z2b");
                name(layers[i].shared_w2, "ffn.shared_experts.w2.z2b"); name(layers[i].idx_wq_b,
                    "attn.indexer.wq_b.z2b");
            }
        };
        slots(rt.z2b_bridge_->layers_, "layers.");
        slots(rt.z2b_bridge_->dspark_layers_, "mtp.");
    }
    const auto& draft_head = rt.owned_dspark_int8_head_;
    trace_name(draft_head.w_int8, "head.int8"); trace_name(draft_head.row_scale, "head.int8_scale");
    trace_name(draft_head.row_wnorm, "head.int8_norm"); trace_name(draft_head.row_bound, "head.int8_bound");
#include "names.inc"
}
// The binder makes tables and unpacks scales. They get the names of the tensors that they are for.
static void name_weights(const Ds41ModelWeights& w) {
    const auto name = [](const void* address, const std::string& text) { trace_name(address, strdup(text.c_str())); };
    const auto fp8 = [&](const Fp8WeightView& v, const std::string& text) { name(v.scale, text + ".scale"); };
    const auto experts = [&](const Mxfp4ExpertTable& t, const std::string& p) {
        name(t.d_w1_ptrs, p + "w1_at"); name(t.d_w2_ptrs, p + "w2_at"); name(t.d_w3_ptrs, p + "w3_at");
        name(t.d_s1_ptrs, p + "s1_at"); name(t.d_s2_ptrs, p + "s2_at"); name(t.d_s3_ptrs, p + "s3_at");
        name(t.d_s1_offs, p + "s1_rows"); name(t.d_s2_offs, p + "s2_rows"); name(t.d_s3_offs, p + "s3_rows");
        name(t.d_w1_tmaps, p + "w1_tiles"); name(t.d_w2_tmaps, p + "w2_tiles"); name(t.d_w3_tmaps, p + "w3_tiles");
        name(t.d_w1_pipe_tmaps, p + "w1_pipe_tiles"); name(t.d_w3_pipe_tmaps, p + "w3_pipe_tiles");
    };
    const auto common = [&](const auto& l, const std::string& p) {
        fp8(l.wq_a, p + "attn.wq_a"); fp8(l.wq_b, p + "attn.wq_b"); fp8(l.wkv, p + "attn.wkv");
        fp8(l.wo_a, p + "attn.wo_a"); fp8(l.wo_b, p + "attn.wo_b");
        fp8(l.shared_w1, p + "ffn.shared_experts.w1"); fp8(l.shared_w2, p + "ffn.shared_experts.w2");
        fp8(l.shared_w3, p + "ffn.shared_experts.w3");
        experts(l.experts, p + "ffn.experts.");
    };
    for (int i = 0; i < kNumLayers; ++i) {
        const auto& l = w.layer(i);
        const std::string p = "layers." + std::to_string(i) + ".";
        common(l, p);
        fp8(l.idx_wq_b, p + "attn.indexer.wq_b");
        name(l.cert_router.w_int8, p + "ffn.gate.int8"); name(l.cert_router.row_scale, p + "ffn.gate.int8_scale");
        name(l.cert_router.row_bound, p + "ffn.gate.int8_bound");
        fp8(l.engram.wkv, p + "engram.wkv"); name(l.engram.qk_prod, p + "engram.product");
    }
    const auto& d = w.dspark();
    fp8(d.main_proj, "mtp.0.main_proj");
    for (int i = 0; i < kDsparkLayers; ++i) common(d.layers[i], "mtp." + std::to_string(i) + ".");
    const auto& h = w.lmhead_g16();
    name(h.coarse, "head.coarse"); name(h.residual, "head.residual"); name(h.bound1, "head.bound1"); name(h.bound2,
        "head.bound2");
}
static void phase(const std::string& name) {
    name_all();
    trace_phase(name.c_str());
}
static void need(bool good, const char* what) {
    if (good) return;
    std::fprintf(stderr, "%s failed: %s\n", what, error.c_str());
    name_all();
    if (const char* path = std::getenv("TRACE_OUT"); path && *path) trace_write(path);
    std::exit(1);
}

struct Rows { std::vector<int32_t> slots, tokens, positions; };
// Where the text of a slot has the token of an image, as if the model had written it: slots and positions.
static std::set<std::pair<int, int>> written;
static void wrote(std::initializer_list<int> slots, std::initializer_list<int> positions) {
    written.clear();
    for (int slot : slots) for (int at : positions) written.insert({slot, at});
}
static void add(Rows& rows, int slot, int from, int count) {
    for (int i = 0; i < count; ++i) {
        rows.slots.push_back(slot);
        rows.tokens.push_back(written.count({slot, from + i}) ? kImageTokenId : 1000 + (from + i) % 5000);
        rows.positions.push_back(from + i);
    }
}
static const SampleParams* params(size_t count) {
    static std::vector<SampleParams> all;
    SampleParams one;
    one.seed = 42;
    one.temperature = 0.6f;
    one.top_p = 1.0f;  // `take_filter` leaves nothing else
    all.assign(count, one);
    return all.data();
}
enum Head { None, Last, Tails, All };   // for which rows the next token is sampled
struct How { uint32_t prompt = 0; Head head = All; bool logits = false; bool greedy = false; };
// Draws some rows of the last pass again with masks, or if `logits`, brings what all ranks have for them to rank 0. `rows`
// has the rows of the pass, or -1 for the last token of `slot`.
static void again(const std::vector<int>& rows, bool logits, int slot = 9) {
    std::vector<grammar::MaskedRow> all;
    for (int row : rows) all.push_back({42, row, slot, rt.kv_pool().slot_seq_len(slot) - 1, 0.6f});
    const uint32_t words = grammar::vocab_words(kVocabSize);
    std::vector<uint32_t> masks(all.size() * words);
    for (uint32_t at = 0; at < masks.size(); ++at) masks[at] = at * 2654435761u;
    std::vector<TokenSampleOutput> drawn(all.size());
    const float* gathered = nullptr;
    const int count = static_cast<int>(all.size());
    if (logits) {
        // It asks whether the ring has this one, and doesn't use it. The hooks without a ring don't have it.
        const auto behind = rt.comm_.allgather_bytes_behind;
        if (!behind) rt.comm_.allgather_bytes_behind = [](auto&&...) { return false; };
        need(rt.gather_row_logits(all.data(), count, &gathered, &error), "gather_row_logits");
        rt.comm_.allgather_bytes_behind = behind;
    }
    else need(rt.sample_rows_masked(all.data(), count, masks.data(), drawn.data(), &error), "sample_rows_masked");
}
// It gives the token after the last row, or 0.
static int32_t forward(const Rows& rows, How how) {
    // What earlier passes left here is copied too, though nobody reads it. Without it the bytes can be compared.
    std::memset(static_cast<void*>(rt.h_dec_meta_slab_), 0, sizeof *rt.h_dec_meta_slab_);
    ForwardOutput out;
    out.lm_head_last_row_only = how.head == Last;
    out.lm_head_slice_tails_only = how.head == Tails;
    out.skip_lm_head = how.head == None;
    out.keep_full_logits = how.logits;
    need(rt.forward_tokens(rows.slots.data(), rows.tokens.data(), rows.positions.data(),
                           static_cast<int>(rows.slots.size()),
                           how.greedy ? nullptr : params(rows.slots.size()), &out, nullptr, nullptr, &error,
                               how.prompt), "forward");
    return out.sampled.empty() ? 0 : std::max(0, out.sampled.back().token_id);
}
static void reset(int slot) {
    need(rt.kv_pool().reset_slot(slot, rt.stream()), "reset");
    rt.reset_dspark_window_slot(slot);
    if (rt.hfd_enabled()) need(rt.reset_hfd_slot(slot), "reset_hfd");
}
static void prefill(int slot, int length, int chunk) {
    reset(slot);
    for (int from = 0; from < length; from += chunk) {
        Rows rows;
        const int count = std::min(chunk, length - from);
        add(rows, slot, from, count);
        forward(rows, {static_cast<uint32_t>(length), from + count == length ? Last : None});
    }
    if (rt.hfd_enabled()) {
        Rows all;
        add(all, slot, 0, length);
        need(rt.prime_hfd_slot(slot, all.tokens.data(), length), "prime_hfd");
    }
}
// A prompt in chunks of `most` rows, with a picture from `first` on. Rank 0 runs the image model, as `submit_vl` does. What
// the hosts send each other then isn't here.
static void picture(int slot, int rows, int first, vision::VisionGrid1214 grid, int most = 16384) {
    reset(slot);
    const int count = static_cast<int>(grid.num_span_tokens());
    void* embeds = nullptr;
    need(cudaMalloc(&embeds, size_t(count) * kHiddenSize * 2) == cudaSuccess, "embeds");
    trace_name(embeds, "d_vis_embeds_1");
    vision::VisionEncoder1214 encoder;
    if (const char* rank = std::getenv("DS41_RANK"); !rank || !std::atoi(rank)) {
        std::vector<float> patches(size_t(grid.num_patches()) * vision::VisionConfig1214::kPatchDim);
        for (size_t i = 0; i < patches.size(); ++i) patches[i] = static_cast<float>(i % 1000);
        encoder.set_vit_mma(true);
        need(encoder.init_from_pack(loader, &error), "init_from_pack");
        need(vision::make_room(encoder, grid, &error), "make_room");
        need(encoder.encode_span_from_host_patches(patches.data(), grid, static_cast<__nv_bfloat16*>(embeds),
                                                   rt.stream(), vision::VisionConfig1214{}, &error), "encode");
    }
    need(cudaStreamSynchronize(rt.stream()) == cudaSuccess, "synchronize");
    std::vector<uint32_t> positions(count);
    std::iota(positions.begin(), positions.end(), first);
    vision::VisionInjectDesc picture;
    picture.d_embeds_bf16 = embeds;
    picture.h_positions = positions.data();
    picture.num_embeds = count;
    for (int from = 0; from < rows; from += most) {
        Rows r;
        const int part = std::min(most, rows - from);
        add(r, slot, from, part);
        for (int at = std::max(first, from); at < std::min(first + count, from + part); ++at)
            r.tokens[at - from] = static_cast<int32_t>(picture.placeholder_id);
        rt.set_next_vision_inject(&picture);
        rt.set_next_vision_class(true);
        forward(r, {static_cast<uint32_t>(rows), from + part == rows ? Last : None});
    }
    rt.set_next_vision_inject(nullptr);
    rt.set_next_vision_class(false);
    need(cudaStreamSynchronize(rt.stream()) == cudaSuccess && cudaFree(embeds) == cudaSuccess, "free");
}
// What `first.py ask` of `tests/digests` sends: prompts of these lengths, each one twice, and each time with the token
// that comes after it.
static void ask(const char* lengths) {
    int slot = 0;
    for (char* end; *lengths; lengths = *end ? end + 1 : end) {
        const int length = static_cast<int>(std::strtol(lengths, &end, 10));
        for (const std::string again : {"", "_again"}) {
            phase("prefill_" + std::to_string(length) + again);
            reset(slot);
            Rows rows, next;
            add(rows, slot, 0, length);
            uint64_t value = length;
            for (int32_t& token : rows.tokens) {
                value = (value * 1103515245 + 12345) % (1u << 31);
                token = 1000 + static_cast<int32_t>((value >> 8) % 100000);
            }
            const int32_t token = forward(rows, {static_cast<uint32_t>(length), Last});
            if (rt.hfd_enabled()) need(rt.prime_hfd_slot(slot, rows.tokens.data(), length), "prime_hfd");
            phase("decode_after_" + std::to_string(length) + again);
            add(next, slot, length, 1);
            next.tokens[0] = token;
            forward(next, {});
            ++slot;
        }
    }
}
// Starts a request that shares 4,096 tokens with another slot.
static void resume(int slot, int of) {
    reset(slot);
    need(rt.kv_pool().share_prefix_pages(slot, of, 4096), "share");
    need(rt.arm_prefix_resume(slot, 4096 - 256, 4096, &error), "resume");
    Rows r;
    add(r, slot, 4096 - 256, 256 + 40);
    rt.set_next_force_prefill_class(true);
    forward(r, {4096 + 40, Last});
    rt.set_next_force_prefill_class(false);
}
// Several short prompts in one pass, as the engine puts them together.
static void prefill_together(const std::vector<int>& slots, int length) {
    Rows rows, window;
    for (int slot : slots) {
        reset(slot);
        const int first = static_cast<int>(rows.slots.size());
        add(rows, slot, 0, length);
        for (int i = std::max(0, length - kSwaWindow); i < length; ++i) {
            window.slots.push_back(slot);
            window.tokens.push_back(first + i);
            window.positions.push_back(i);
        }
    }
    forward(rows, {0, Tails});
    const int count = static_cast<int>(window.slots.size());
    if (rt.defer_dspark_seed_enabled())
        need(rt.defer_dspark_window_from_batch(window.slots.data(), window.tokens.data(), window.positions.data(),
                                               count, &error), "window");
    else need(rt.commit_dspark_window_from_batch(window.slots.data(), window.tokens.data(), window.positions.data(),
                                                 count, &error), "window");
}
// One pass over `count` rows, up to six for each slot, as when drafts are checked.
static void wide(int count, How how = {}) {
    Rows rows;
    for (int slot = 0; static_cast<int>(rows.slots.size()) < count; ++slot)
        add(rows, slot, rt.kv_pool().slot_seq_len(slot), std::min(6, count - static_cast<int>(rows.slots.size())));
    forward(rows, how);
}
// `own` says how many of the `k` guesses each slot has asked for, if not all.
static void draft(const std::vector<int32_t>& slots, int k, const std::vector<int32_t>& own = {}) {
    const int b = static_cast<int>(slots.size());
    std::vector<int32_t> tokens(b, 1000), last(b), out(b * k);
    std::vector<float> confidence(b * k);
    for (int i = 0; i < b; ++i) last[i] = rt.kv_pool().slot_seq_len(slots[i]) - 1;
    need(rt.set_p19c_draft_state(nullptr, nullptr, b, false, false, false, &error), "set_p19c_draft_state");
    need(rt.set_p25b_draft_state(nullptr, nullptr, nullptr, b, false, false, rt.hfd_enabled(), true, true, &error),
         "set_p25b_draft_state");
    need(rt.set_proposal_scales(1.0f, 1.0f, false), "set_proposal_scales");
    rt.prepare_dspark_stream_mailbox(b, k);
    need(rt.draft_dspark_block(slots.data(), tokens.data(), last.data(), b, k, params(b), 1.0, out.data(), &error,
                               confidence.data(), false, false, own.empty() ? nullptr : own.data()),
         "draft");
}
// Drafts what comes after `token` instead of the guess at place `before` of the last draft, which had one slot.
static void follow(int slot, int before, int token, int wanted) {
    int32_t tokens[2];
    double sure[2];
    const int last = rt.kv_pool().slot_seq_len(slot) - 1;
    need(rt.draft_dspark_fork_continuation(before, token, wanted, last, params(1)[0], 1.0, tokens, sure, &error),
         "follow");
}
// Checks `k` drafts per slot, and keeps `kept` of each.
static void verify(const std::vector<int32_t>& slots, int k, int kept) {
    auto& pool = rt.kv_pool();
    std::vector<int32_t> depth(slots.size(), k), base;
    Rows rows;
    for (int slot : slots) {
        base.push_back(pool.slot_seq_len(slot));
        add(rows, slot, base.back(), k + 1);
    }
    if (slots.size() > 1 && rt.kv_batch_snapshot_enabled())
        need(pool.snapshot_slots_for_spec_batch(slots.data(), depth.data(), static_cast<int>(slots.size()),
                                                rt.stream()), "snapshot");
    else for (int slot : slots) need(pool.snapshot_slot_for_spec(slot, k, rt.stream()), "snapshot");
    forward(rows, {});
    std::vector<int32_t> window_slots, window_rows, window_positions;
    for (size_t i = 0; i < slots.size(); ++i) {
        const int first = static_cast<int>(i) * (k + 1), length = base[i] + kept + 1;
        need(rt.commit_slot_tap_from_batch(slots[i], first + kept, &error), "commit_slot_tap");
        need(pool.truncate_slot(slots[i], length, rt.stream()), "truncate");
        rt.clear_rolled_back_slot_fault(slots[i], length);
        rt.truncate_dspark_window_slot(slots[i], length);
        for (int j = 0; j <= kept; ++j) {
            window_slots.push_back(slots[i]);
            window_rows.push_back(first + j);
            window_positions.push_back(base[i] + j);
        }
    }
    need(rt.commit_dspark_window_from_batch(window_slots.data(), window_rows.data(), window_positions.data(),
                                                 static_cast<int>(window_slots.size()), &error,
                                                     rt.dspark_fast_p17f_enabled()), "window");
}

// Checks five drafts of slot 9 together with other tokens after some of them, in slots of their own: `depth` drafts are
// before such a branch, and it has `lengths` tokens. The winner keeps `kept` of these. Without one the slot keeps so
// many drafts of its own.
static void branch(std::vector<int> depth, std::vector<int> lengths, int winner, int kept) {
    auto& pool = rt.kv_pool();
    const int base = pool.slot_seq_len(9), forks[] = {40, 41};
    need(pool.snapshot_slot_for_spec(9, 5, rt.stream()), "snapshot");
    need(pool.prepare_fork_slots(9, static_cast<int>(depth.size()), forks, base, depth.data(), rt.stream(),
                                 lengths.data()), "prepare_fork");
    Rows r;
    add(r, 9, base, 6);
    for (size_t i = 0; i < depth.size(); ++i) add(r, forks[i], base + depth[i] + 1, lengths[i]);
    forward(r, {});
    if (winner >= 0) need(pool.truncate_slot(9, base + depth[winner] + 1, rt.stream()), "truncate");
    need(pool.finish_fork_slots(9, winner, rt.stream(), kept), "finish_fork");
    // The rows that stay go into the drafter's window, as in `exec_finish_fork_locked` and `exec_worker_truncate_locked`.
    int first = 6;
    for (int i = 0; i < winner; ++i) first += lengths[i];
    const int own = winner >= 0 ? depth[winner] + 1 : kept + 1, of_branch = winner >= 0 ? kept : 0;
    need(rt.commit_slot_tap_from_batch(9, winner >= 0 ? first + kept - 1 : kept, &error), "commit_slot_tap");
    if (winner < 0) need(pool.truncate_slot(9, base + kept + 1, rt.stream()), "truncate");
    rt.truncate_dspark_window_slot(9, base + own);
    std::vector<int32_t> window_slots, window_rows, window_positions;
    for (int i = 0; i < own + of_branch; ++i) {
        window_slots.push_back(9);
        window_rows.push_back(i < own ? i : first + i - own);
        window_positions.push_back(base + i);
    }
    need(rt.commit_dspark_window_from_batch(window_slots.data(), window_rows.data(), window_positions.data(),
                                            own + of_branch, &error, rt.dspark_fast_p17f_enabled()), "window");
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "original PACK TRACE\n"); return 2; }
    setenv("TRACE_OUT", argv[2], 0);
    const int rank = std::atoi(std::getenv("DS41_RANK") ? std::getenv("DS41_RANK") : "0");

    trace_phase("load");
    // As `ds41_engine_create` does it.
    const auto sorted = page_kinds::switch_from_env(4);
    pack::PackLoadOptions how;
    if (sorted.weights()) how.slab_memory = {&page_kinds::alloc, &page_kinds::release, 3072, sorted.experts()};
    need(loader.load_file(argv[1], how), "load_file");
    need(!sorted.speeds() || page_kinds::log_speed(loader.slab_data(), loader.payload_bytes(), rank, "weights"),
         "log_speed");
    static Ds41ModelWeights weights;
    for (const auto& entry : loader.entries_) trace_name(loader.tensor_data(&entry), entry.name);
    need(weights.bind_from_pack(loader, rank, 4, true, &error), "bind_from_pack");
    need(weights.build_lmhead_g16_from_bf16(&error), "build_lmhead_g16");
    name_weights(weights);

    trace_phase("start");
    ForwardConfig config;
    config.max_slots = 64;
    config.kv_pool_tokens = 20971520;
    config.max_model_len = 1048576;
    config.max_batch_tokens = 16384;
    config.min_free_ram_mib = 3072;
    config.decode_max_m = conc_unify::decode_max_m(std::getenv("DS41_DECODE_MAX_M"));
    static auto hooks = with_ring(trace::hooks(rank), rank);
    static auto engram = trace::engram();
    need(rt.init(&weights, config, hooks, engram, &error), "init");
#if __has_include("ds41_digests.hpp")
    // With the patch of `tests/digests`. The mover makes these when it has loaded, and not in its first pass.
    need(ds41::digests::allocate(), "digests");
    trace_name(ds41::digests::state().streams, "d_digest_rows");
    trace_name(ds41::digests::state().heads, "d_digest_heads");
#endif
    if (real_ring_stream) real_ring_stream(rt.stream());
    rt.set_vision_enabled(true);
    rt.set_gumbel_top8_config(gumbel_top8::parse_top8_switch_config_env(), bverify::SpecVerifyMode::Gumbel);
    phase("warm");
    if (prewarm_prefill_resources) need(prewarm_prefill_resources(rt, &error), "prewarm");

    if (const char* lengths = std::getenv("TRACE_PROMPTS")) {
        ask(lengths);
        phase("stop");
        rt.destroy();
        trace_write(argv[2]);
        return 0;
    }
    const auto run = [](const std::string& name, auto&& work) { phase(name); work(); };
    int slot = 0;
    for (int length : {12, 100, 600, 1000, 1500, 2000, 5000, 9000, 16384, 40000})
        run("prefill_" + std::to_string(length), [&] { prefill(slot++, length, 16384); });
    run("prefill_3x300", [] { prefill_together({10, 11, 12}, 300); });
    run("prefill_24x64", [] {
        std::vector<int> slots;
        for (int s = 10; s < 34; ++s) slots.push_back(s);
        prefill_together(slots, 64);
    });
    run("prefill_sliced", [] {
        static const uint32_t cuts = 1u << 5 | 1u << 12;
        rt.set_prefill_slice(&cuts, [](int layer) { trace_line(nullptr, ("yield "
            + std::to_string(layer)).c_str()); return true; });
        prefill(9, 9000, 16384);
        rt.set_prefill_slice(nullptr, nullptr);
    });
    // Twice, since the first time only captures a graph and the second one launches it.
    for (int i = 0; i < 2; ++i) {
        const std::string again = i ? "_again" : "";
        run("decode_1" + again, [] { Rows r; add(r, 0, rt.kv_pool().slot_seq_len(0), 1); forward(r, {}); });
        run("decode_4" + again, [] {
            Rows r;
            for (int s = 0; s < 4; ++s) add(r, s, rt.kv_pool().slot_seq_len(s), 1);
            forward(r, {});
        });
        run("draft_1" + again, [] { draft({9}, 5); });
        run("verify_1" + again, [] { verify({9}, 5, 2); });
        run("draft_4" + again, [] { draft({0, 1, 2, 3}, 5); });
        run("verify_4" + again, [] { verify({0, 1, 2, 3}, 5, 5); });
        run("draft_1_deep" + again, [] { draft({9}, 7); });
        run("verify_1_deep" + again, [] { verify({9}, 7, 7); });
    }
    for (int rows : {2, 3, 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 49, 64, 65, 96, 128, 129, 192})
        run("decode_" + std::to_string(rows) + "_rows", [&] { wide(rows); });
    for (int slots : {2, 8, 16, 32}) run("draft_" + std::to_string(slots), [&] {
        std::vector<int32_t> list;
        for (int s = 0; s < slots; ++s) list.push_back(s);
        draft(list, 5);
    });
    run("decode_greedy", [] { wide(6, {0, All, false, true}); });
    run("decode_logits", [] { wide(6, {0, All, true, false}); });
    run("fork", [] { branch({1, 2}, {1, 1}, 0, 1); });
    static SlotStateCheckpoint saved, resident;
    run("checkpoint", [] { need(rt.checkpoint_slot_state(9, saved, &error, false, true), "checkpoint"); });
    run("restore", [] { need(rt.restore_slot_state(9, saved, &error), "restore"); });
    run("checkpoint_in_place", [] { need(rt.checkpoint_slot_state(9, resident, &error, true, true),
                                         "checkpoint in place"); });
    run("sample", [] {
        TokenSampleOutput token;
        need(rt.sample_from_slot_last_hidden(9, rt.kv_pool().slot_seq_len(9) - 1, params(1), &token, &error), "sample");
    });
    // Parks a slot's text, and starts another request that shares 4,096 of its tokens.
    run("resume", [] { resume(8, 9); });
    run("image", [] { picture(7, 1200, 100, {5, 592}); });
    // Two tokens of a branch with three stay, then three, the one of the second branch, and none of a branch.
    run("fork_deep", [] { branch({1, 2}, {3, 1}, 0, 2); });
    run("fork_whole", [] { branch({0, 4}, {3, 1}, 0, 3); });
    run("fork_second", [] { branch({1, 3}, {1, 1}, 1, 1); });
    run("fork_nothing", [] { branch({2}, {2}, -1, 1); });
    // Between 2561 and 4095 rows the first step of the experts has a kernel that no other prompt here needs.
    run("prefill_3000", [] { prefill(50, 3000, 16384); });
    // From 12000 to 14335 rows it has yet another one. The odd count also leaves an entry of the index incomplete.
    run("prefill_13001", [] { prefill(51, 13001, 16384); });
    // With a picture, a long chunk runs in one batch. From 12000 rows on the experts have another kernel there too, and
    // above 9216 a rank has more rows than of any chunk in two batches.
    // The pictures are the largest one, one with many lines, and one of two.
    const std::pair<int, vision::VisionGrid1214> pictures[] = {{9000, {3, 3063}}, {13001, {41, 215}}, {16383, {6, 1530}}};
    for (const auto& [rows, grid] : pictures)
        run("image_" + std::to_string(rows), [rows, grid] { picture(52, rows, rows / 4, grid); });
    // A chunk ends in the middle of the picture.
    run("image_cut", [] { picture(52, 3000, 1500, {3, 3063}, 2000); });
    // The model has written the token of an image itself, and no picture comes with it.
    run("prefill_100_written", [] { wrote({52}, {0, 40, 41, 99}); prefill(52, 100, 16384); });
    run("prefill_1200_written", [] { wrote({52}, {7, 600, 601, 602, 1198}); prefill(52, 1200, 16384); });
    run("prefill_2x301_written", [] { wrote({52}, {150, 299, 301}); prefill(52, 602, 301); });
    run("prefill_4200_written", [] {
        wrote({52, 53}, {3838, 3900, 4095, 4096, 4200, 4203, 4205});
        prefill(52, 4200, 16384);
    });
    for (const char* name : {"decode_written", "decode_after_written"}) run(name, [] {
        Rows r;
        add(r, 52, rt.kv_pool().slot_seq_len(52), 1);
        forward(r, {});
    });
    run("verify_written", [] { verify({52}, 5, 3); });
    run("resume_written", [] { resume(53, 52); wrote({}, {}); });
    // Two chunks with an odd number of rows: the second one starts with the second row of a pair. The longest ones go in
    // two batches, and those of 5001 leave out rows between two layers.
    for (int count : {301, 1001, 5001, 9001})
        run("prefill_2x" + std::to_string(count), [&] { prefill(51, 2 * count, count); });
    // The prompt's last 128 rows are in both chunks.
    run("prefill_301_and_50", [] { prefill(51, 351, 301); });
    // 100 tokens come after the fourth chunk. So in the upper layers it has too few rows for the ranks to share, and they
    // tell each other what layers 20 to 32 have chosen. From 32768 tokens on layer 20 also chooses the blocks of entries
    // that those after it search, and these go around too.
    run("prefill_36100", [] { prefill(51, 36100, 9000); });
    // Few rows, of which one or all can use more than 16384 entries, and then the most drafts that can be taken back.
    for (const auto& slots : {std::vector<int>{51}, {0, 51, 1}, {51, 0, 1, 2, 3, 9, 4, 5}})
        run("decode_far_of_" + std::to_string(slots.size()), [&] {
            Rows r;
            for (int s : slots) add(r, s, rt.kv_pool().slot_seq_len(s), 1);
            forward(r, {});
        });
    run("verify_far", [] { verify({51}, 5, 2); });
    run("verify_far_deep", [] { verify({51}, 7, 2); });
    run("verify_most", [] { verify({9}, 15, 4); });
    run("verify_most_far", [] { verify({51, 9}, 15, 9); });
    run("verify_least", [] { verify({9}, 1, 0); });
    // Fewer guesses than the drafter's layers always make, and then other tokens in the place of a guess.
    for (int k : {1, 2, 3, 4, 5}) run("draft_1_of_" + std::to_string(k), [&] { draft({9}, k); });
    run("draft_follow", [] { follow(9, 0, 2000, 2); });
    run("draft_follow_one", [] { follow(9, 2, 2001, 1); });
    // So that more slots have rows. This is `prefill_24x64` again, and has another name in the mover's trace.
    run("more_slots", [] {
        std::vector<int> slots;
        for (int s = 34; s < 58; ++s) slots.push_back(s);
        prefill_together(slots, 64);
    });
    // The number of rows chooses the kernels, and many slots have shorter blocks.
    const std::pair<int, int> shapes[] = {{2, 3}, {4, 3}, {8, 3}, {16, 3}, {32, 3}, {4, 7}, {3, 7}, {7, 3}, {6, 5},
                                          {8, 1}, {12, 2}, {12, 5}, {20, 4}, {24, 7}, {32, 6}, {44, 2}, {56, 3}};
    for (const auto& shape : shapes) {
        const int slots = shape.first, k = shape.second;
        run("draft_" + std::to_string(slots) + "_of_" + std::to_string(k), [&] {
            std::vector<int32_t> list(slots);
            for (int i = 0; i < slots; ++i) list[i] = i;
            draft(list, k);
        });
    }
    run("draft_uneven", [] { draft({0, 1, 2, 3}, 7, {7, 3, 6, 5}); });
    // One row for each slot, as without drafts. The slots that aren't in use yet, and those of the branches, get rows
    // first. That is `prefill_24x64` again, and has another name in the mover's trace.
    for (int from : {0, 34, 49}) run("fill_" + std::to_string(from), [&] {
        std::vector<int> slots;
        for (int s = from; s < (from ? from + 15 : 9); ++s) if (s != 50 && s != 51) slots.push_back(s);
        prefill_together(slots, 64);
    });
    for (int slots : {2, 8, 9, 16, 17, 32, 33, 48, 49, 64}) run("decode_" + std::to_string(slots) + "_slots", [&] {
        Rows r;
        for (int s = 0; s < slots; ++s) add(r, s, rt.kv_pool().slot_seq_len(s), 1);
        forward(r, {});
    });
    // Short prompts on both sides of each number of rows at which some kernel, its grid or an order changes.
    for (int length : {1, 2, 3, 4, 8, 9, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 128, 129, 159, 160, 192, 193, 256,
                       257, 512, 513, 639, 640, 641})
        run("prefill_" + std::to_string(length), [&] { prefill(52, length, 16384); });
    // One more slab of pages than at the start, and its memory goes back again.
    run("map", [] { need(rt.kv_pool().vmm_map_slabs({8}, 3072, rt.stream()) == kv_vmm::MapResult::kOk, "map"); });
    run("unmap", [] { need(rt.kv_pool().vmm_unmap_slabs({8}, rt.stream()), "unmap"); });
    // Rows whose token a schema refused, or for which rank 0 chooses among fewer tokens. The rows are of the pass before.
    for (bool logits : {false, true}) {
        const std::string what = logits ? "logits_" : "again_";
        run(what + "of_6", [&] { wide(6); again({0}, logits); });
        for (const std::vector<int>& rows : {std::vector<int>{3}, {1, 2}, {0, 2, 5}, {0, 1, 2, 3, 4, 5}})
            run(what + std::to_string(rows.size()) + "_rows", [&] { again(rows, logits); });
        run(what + "of_40", [&] { wide(40); again({0, 1, 2, 3, 20, 37, 38, 39}, logits); });
        run(what + "last", [&] { again({-1}, logits); });
        run(what + "last_two", [&] { again({-1, -1}, logits); });
        run(what + "after_a_prompt", [&] { prefill(52, 700, 16384); again({-1}, logits, 52); });
        run(what + "after_long", [&] { prefill(52, 2000, 16384); again({-1}, logits, 52); });
    }
    phase("stop");
    rt.destroy();
    trace_write(argv[2]);
    return 0;
}
