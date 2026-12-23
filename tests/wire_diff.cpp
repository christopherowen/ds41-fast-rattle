// Compares `wire` with the C++ that it replaces, by way of the program `wire/check`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   c++ -std=c++20 -O2 -I$DS41/include -I$DS41/src tests/wire_diff.cpp -o wire_diff && ./wire_diff COUNT SEED PROGRAM [ARG...]
//
// The structs, the trailer's `write_inline_trailer` and `read_inline_trailer`, `plan_ctrl_send`, `RdmaCtrlSyncState`
// and `verify_cluster_agreement` are the C++ itself. The functions that put a whole message together are members of the
// cluster's class, which needs CUDA and sockets, so `Message` below repeats the order of their copies, from lines 1956
// to 2623 of src/engine/06_cluster_mesh.cuh.
#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_fork_wire.hpp"
#include "ds41_nvme_kv_store.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_propcal.hpp"
#include "ds41_startup_agree.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// These two are in headers that need CUDA.
namespace ds41::c1_pipe { constexpr uint32_t kCommandMask = 0xffu << 12; }
namespace ds41::runtime { struct Ds41KvPool { static constexpr int kMaxForkBranches = 4; }; }
#define DS41_ENGINE_TU
#include "engine/05_ctrl_protocol.cuh"

namespace {
using Words = std::vector<uint32_t>;
using ds41::StartupAgreement;
using Trailers = ds41::ctrl::CoalescedTruncateState<WireTruncateItem, WireForkCmd>;

std::mt19937_64 rng;
int64_t any(int64_t low, int64_t high) { return std::uniform_int_distribution<int64_t>(low, high)(rng); }
bool chance(int of) { return any(1, of) == 1; }
int32_t natural() { return int32_t(chance(4) ? any(0, INT32_MAX) : any(0, 5000)); }
int32_t optional() { return chance(3) ? -1 : natural(); }
uint32_t word() { return uint32_t(rng()); }
Words words(size_t count) { Words out(count); for (auto& it : out) it = word(); return out; }
Words slots(size_t count) { Words out(count); for (auto& it : out) it = uint32_t(any(0, 63)); return out; }

struct Message {
    Words bytes;
    template <class T> void put(const T& value) { put(&value, 1); }
    template <class T> void put(const T* values, size_t count) {
        static_assert(sizeof(T) % 4 == 0 && std::is_trivially_copyable_v<T>);
        const size_t start = bytes.size();
        bytes.resize(start + count * sizeof(T) / 4);
        if (count) std::memcpy(bytes.data() + start, values, count * sizeof(T));
    }
    void put(const Words& all) { put(all.data(), all.size()); }
};

// What the program should find.
struct Found {
    Words out;
    void one(uint32_t value) { out.push_back(value); }
    void wide(uint64_t value) { one(uint32_t(value)); one(uint32_t(value >> 32)); }
    void option(int32_t value) { if (value < 0) one(0); else { one(1); one(uint32_t(value)); } }
    void list(const Words& all) { one(uint32_t(all.size())); out.insert(out.end(), all.begin(), all.end()); }
    void sample(const WireSampleParams& it) {
        uint32_t bits[2];
        std::memcpy(&bits[0], &it.temperature, 4); std::memcpy(&bits[1], &it.top_p, 4);
        wide(it.seed); one(bits[0]); one(bits[1]); one(uint32_t(it.top_k)); one(uint32_t(it.draft_k));
    }
    void samples(const std::vector<WireSampleParams>& all) { one(uint32_t(all.size())); for (const auto& it : all) sample(it); }
    void fork(const WireForkCmd& it) {
        one(uint32_t(it.src_slot)); one(uint32_t(it.base_pos)); option(it.winner_idx); one(uint32_t(it.num_forks));
        for (int i = 0; i < it.num_forks; ++i) {
            one(uint32_t(it.fork_slot[i])); one(uint32_t(it.j_star[i])); option(it.sib_batch_row[i]);
            one(uint32_t(it.alt_tok[i])); one(uint32_t(it.fork_len[i]));
        }
        one(uint32_t(it.win_fork_kv_len)); option(it.cont_tok[0]); option(it.cont_tok[1]);
    }
    void trailer(bool has_fork, const WireForkCmd& its, const std::vector<WireTruncateItem>& items) {
        one(has_fork);
        if (has_fork) fork(its);
        one(uint32_t(items.size()));
        for (const auto& it : items) {
            one(uint32_t(it.slot_id)); one(uint32_t(it.new_len)); option(it.tap_batch_row); option(it.batch_start_row); option(it.base_pos);
        }
    }
};

WireForkCmd any_fork() {
    WireForkCmd it;
    it.src_slot = int32_t(any(0, 63)); it.base_pos = natural(); it.num_forks = int32_t(any(1, 4));
    it.winner_idx = int32_t(any(-1, it.num_forks - 1));
    for (int i = 0; i < it.num_forks; ++i) {
        it.fork_slot[i] = int32_t(any(0, 63)); it.j_star[i] = natural(); it.sib_batch_row[i] = optional();
        it.alt_tok[i] = natural(); it.fork_len[i] = int32_t(any(1, 3));
    }
    it.win_fork_kv_len = int32_t(any(0, 3)); it.cont_tok[0] = optional(); it.cont_tok[1] = optional();
    return it;
}

std::vector<WireTruncateItem> any_items(int least) {
    std::vector<WireTruncateItem> all(size_t(chance(8) ? any(least, 64) : any(least, 4)));
    for (auto& it : all) it = {int32_t(any(0, 63)), natural(), optional(), optional(), optional()};
    return all;
}

struct AnyTrailer {
    bool has_fork = chance(2);
    WireForkCmd fork = any_fork();
    std::vector<WireTruncateItem> items = any_items(has_fork ? 0 : 1);
    Words written() const {
        Trailers state;
        state.stage(items.data(), int(items.size()), has_fork ? &fork : nullptr);
        Words out(state.inline_payload_bytes() / 4);
        if (state.write_inline_trailer(reinterpret_cast<uint8_t*>(out.data())) != out.size() * 4) std::exit(2);
        return out;
    }
    void found(Found& out) const { out.trailer(has_fork, fork, items); }
};

struct Reader {
    const uint8_t* rest; size_t left;
    bool read_exact(void* out, size_t size) {
        if (left < size) return false;
        std::memcpy(out, rest, size); rest += size; left -= size; return true;
    }
};

// The program refuses these, which `read_inline_trailer` takes but no rank writes.
bool is_written(const Words& bytes, bool has_fork, const WireForkCmd& f, const std::vector<WireTruncateItem>& items) {
    const auto small = [](int32_t value) { return value >= -1; };
    bool fine = (bytes[0] >> 17) == 0;
    if (has_fork) {
        fine = fine && f.src_slot >= 0 && f.src_slot < 64 && f.base_pos >= 0 && f.num_forks >= 1 && f.num_forks <= 4 &&
               f.winner_idx >= -1 && f.winner_idx < f.num_forks && f.win_fork_kv_len >= 0 && small(f.cont_tok[0]) &&
               small(f.cont_tok[1]) && f.pad_p28a == 0;
        for (int i = 0; fine && i < 4; ++i)
            fine = i < f.num_forks ? f.fork_slot[i] >= 0 && f.fork_slot[i] < 64 && f.j_star[i] >= 0 && small(f.sib_batch_row[i]) &&
                                         f.alt_tok[i] >= 0 && f.fork_len[i] >= 1
                                   : f.fork_slot[i] == -1 && f.j_star[i] == -1 && f.sib_batch_row[i] == -1 && f.alt_tok[i] == -1 &&
                                         f.fork_len[i] == 1;
    }
    for (const auto& it : items)
        fine = fine && it.slot_id >= 0 && it.slot_id < 64 && it.new_len >= 0 && small(it.tap_batch_row) && small(it.batch_start_row) &&
               small(it.base_pos);
    return fine;
}

struct Requests {
    Words input;
    std::vector<Words> expected;
    std::vector<std::string> names;
    std::map<std::string, int> counts;
    void add(uint32_t kind, const Words& bytes, const Words& found, const std::string& name) {
        input.push_back(kind); input.push_back(uint32_t(bytes.size())); input.insert(input.end(), bytes.begin(), bytes.end());
        expected.push_back(found); names.push_back(name); ++counts[name];
    }
};

void trailer(Requests& all) {
    const AnyTrailer it;
    Words bytes = it.written();
    const size_t used = bytes.size();
    const Words more = words(size_t(any(0, 3)));
    bytes.insert(bytes.end(), more.begin(), more.end());
    Found found;
    found.one(1); found.one(uint32_t(used)); it.found(found);
    all.add(1, bytes, found.out, "trailer");

    // One word is another, or the end is missing.
    if (chance(3)) bytes.resize(size_t(any(0, int64_t(used) - 1)));
    else {
        const int32_t odd[] = {-2, -1, 0, 1, 3, 4, 5, 64, 65, INT32_MIN, 1 << 16, (1 << 16) + 65, 1 << 17, int32_t(word())};
        bytes[chance(4) ? 0 : size_t(any(0, int64_t(used) - 1))] = uint32_t(odd[any(0, 13)]);
    }
    Reader reader{reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size() * 4};
    std::vector<WireTruncateItem> items; bool has_fork = false; WireForkCmd fork;
    const bool read = Trailers::read_inline_trailer(reader, items, has_fork, fork, 64);
    Found other;
    if (read && is_written(bytes, has_fork, fork, items)) {
        other.one(1); other.one(uint32_t(bytes.size() - reader.left / 4)); other.trailer(has_fork, fork, items);
        all.add(1, bytes, other.out, "changed trailer that both take");
    } else {
        other.one(0);
        all.add(1, bytes, other.out, read ? "changed trailer that only the C++ takes" : "changed trailer that both refuse");
    }
}

std::vector<WireSampleParams> any_samples(size_t count, bool depths) {
    std::vector<WireSampleParams> all(count);
    for (auto& it : all) it = {rng(), float(any(0, 200)) / 100, float(any(0, 100)) / 100, int32_t(any(-1, 100)), depths ? int32_t(any(1, 8)) : 0};
    return all;
}

void message(Requests& all) {
    Message out; Found found; const char* name = "";
    const auto header = [&](uint32_t op, uint32_t count, uint32_t flags, uint32_t total) { out.put(StepCmdHeader{kCtrlMagic, op, count, flags, total}); };
    const uint32_t slot = uint32_t(any(0, 63));
    switch (any(0, 17)) {
    case 0: name = "NOP"; header(CMD_NOP, 0, 0, 0); found.one(0); break;
    case 1: case 2: {
        name = "FORWARD";
        const bool pair = chance(20), forced = !pair && chance(8), plain = pair || forced;
        const size_t M = size_t(pair ? any(24577, 32768) : forced ? any(1, 1024) : chance(20) ? any(1, 16384) : any(1, 40));
        const bool sp = chance(2), snap = !plain && chance(3), fork = !plain && chance(3), ahead = chance(3), trunc = chance(3);
        const bool image = !plain && chance(5), slice = !plain && !image && chance(4);
        uint32_t flags = uint32_t(any(0, 1)) * 2 + 4 + (pair ? 0 : uint32_t(any(0, 3)) * 8) + uint32_t(any(0, 1)) * kFwdFlagDisablePbCert +
                         uint32_t(any(0, 255)) * (1u << 12) + (plain ? 0 : uint32_t(any(0, 3)) * 32) + (forced ? kFwdFlagForcePrefillClass : 0) +
                         (!plain && !image && !slice && chance(4) ? kFwdFlagVisionClass : 0);
        flags |= (sp ? 1u : 0) | (snap ? kFwdFlagInlineSnapshotSpec : 0) | (fork ? kFwdFlagInlinePrepareFork : 0) |
                 (ahead ? kFwdFlagInlineEngramLookahead : 0) | (trunc ? kFwdFlagInlineTruncate : 0) | (image ? kFwdFlagHasVisionChunk : 0) |
                 (slice ? kFwdFlagPrefillSlice : 0) | (pair ? kFwdFlagPaired32k : 0);
        const uint32_t total = plain ? uint32_t(M) + 40000 : uint32_t(any(0, 100000));
        const Words ids = slots(M), tokens = words(M); Words positions = words(M);
        for (auto& it : positions) it %= 900000;
        if (pair) positions[0] = 0;
        header(CMD_FORWARD, uint32_t(M), flags, total);
        out.put(ids); out.put(tokens); out.put(positions);
        found.one(1); found.one(flags); found.one(total); found.list(ids); found.list(tokens); found.list(positions);
        const auto samples = any_samples(sp ? M : 0, false);
        out.put(samples.data(), samples.size()); found.samples(samples);
        found.one(snap);
        if (snap) {
            const size_t B = size_t(any(1, 64)); const Words its = slots(B), ks = words(B);
            out.put(uint32_t(B)); out.put(its); out.put(ks); found.list(its); found.list(ks);
        }
        found.one(fork);
        if (fork) { const WireForkCmd it = any_fork(); out.put(it); found.fork(it); }
        found.one(ahead);
        if (ahead) {
            const Words next = words(size_t(chance(10) ? any(5, 16384) : any(5, 60)));
            const int ma = chance(2) ? int(any(1, int64_t(next.size() - 1) / 4)) * 4 : 0;
            const WireEngramLookaheadHdr it{pair ? int32_t(ids[0]) : int32_t(slot), pair ? int32_t(M) : int32_t(any(0, 1000000)), int32_t(next.size()), ma, ma ? 1u : 0u, 0u};
            out.put(it); out.put(next);
            found.one(uint32_t(it.slot_id)); found.one(uint32_t(it.pos0)); found.one(uint32_t(ma)); found.list(next);
        }
        found.one(trunc);
        if (trunc) { const AnyTrailer it; out.put(it.written()); it.found(found); }
        const uint32_t seq = word() | 1u;
        if (image) out.put(seq);
        found.option(-1); if (image) { found.out.back() = 1; found.one(seq); }
        found.one(slice);
        if (slice) { const WirePrefillSlice it{word() | 1u, uint32_t(any(1, 0x7ffff)) * 4}; if (!it.valid()) std::exit(2); out.put(it); found.one(it.generation); found.one(it.cuts); }
        if (pair) { const WirePaired32k it{16384, int32_t(M) - 16384}; if (!it.valid(int(M))) std::exit(2); out.put(it); }
        break;
    }
    case 3: { name = "RESET_SLOT"; const uint32_t mode = uint32_t(any(0, 2)); header(CMD_RESET_SLOT, slot, mode, 0); found.one(2); found.one(slot); found.one(mode); break; }
    case 4: name = "SHUTDOWN"; header(CMD_SHUTDOWN, 0, 0, 0); found.one(3); break;
    case 5: case 6: {
        name = "DRAFT_DSPARK";
        const size_t B = size_t(chance(8) ? any(1, 64) : any(1, 6));
        const bool sp = chance(2), depths = sp && chance(2), scales = chance(2), cal = chance(3), suffix = chance(3), tau = chance(3), prior = chance(3);
        const bool gate = chance(2), some = chance(2), every = chance(2), trunc = chance(2), mask = gate && some && !every;
        const uint32_t flags = uint32_t(any(1, 8)) | (sp ? 0x10000u : 0) | (chance(2) ? 0x20000u : 0) | (scales ? 0x40000u : 0) | (chance(2) ? 0x80000u : 0) |
            (cal ? 0x100000u : 0) | (cal && chance(2) ? 0x200000u : 0) | (suffix ? 0x400000u : 0) | (chance(2) ? 0x800000u : 0) | (tau ? 0x1000000u : 0) |
            (prior ? 0x2000000u : 0) | (gate ? 0x4000000u : 0) | (some ? 0x8000000u : 0) | (every ? 0x10000000u : 0) | (depths ? kDraftFlagSlotDepth : 0) |
            (trunc ? kDraftFlagInlineTruncate : 0);
        const Words ids = slots(B), tokens = words(B), positions = words(B);
        header(CMD_DRAFT_DSPARK, uint32_t(B), flags, 0);
        out.put(ids); out.put(tokens); out.put(positions);
        found.one(4); found.one(flags); found.list(ids); found.list(tokens); found.list(positions);
        const auto samples = any_samples(sp ? B : 0, depths);
        out.put(samples.data(), samples.size()); found.samples(samples);
        const uint64_t scale = rng();
        found.one(scales ? 2 : 0);
        if (scales) { out.put(scale); found.wide(scale); }
        const size_t table = (cal ? sizeof(ds41::propcal_p19c::DevicePropCalTable5x4) : 0) + (suffix ? sizeof(ds41::propcal_p19c::DeviceSlotSuffixTable) : 0) +
                             (tau ? sizeof(float) : 0) + (prior ? sizeof(ds41::p25b::DeviceSamSoftPriorTable) : 0);
        const Words tables = words(B * table / 4);
        out.put(tables); found.list(tables);
        found.one(mask ? uint32_t(B) : 0);
        for (size_t i = 0; mask && i < B; ++i) { const int32_t it = chance(2) ? -1 : int32_t(ids[i]); out.put(it); found.option(it); }
        found.one(trunc);
        if (trunc) { const AnyTrailer it; out.put(it.written()); it.found(found); }
        break;
    }
    case 7: {
        name = "SNAPSHOT_SPEC"; const size_t B = size_t(any(1, 64)); const Words ids = slots(B), ks = words(B);
        header(CMD_SNAPSHOT_SPEC, uint32_t(B), 0, 0); out.put(ids); out.put(ks); found.one(5); found.list(ids); found.list(ks); break;
    }
    case 8: {
        name = "TRUNCATE_SLOT"; const AnyTrailer it;
        header(CMD_TRUNCATE_SLOT, uint32_t(it.items.size()), it.has_fork ? 1u : 0u, 0);
        if (it.has_fork) out.put(it.fork);
        out.put(it.items.data(), it.items.size());
        found.one(6); it.found(found); break;
    }
    case 9: { name = "CHECKPOINT_SLOT"; const uint32_t id = word(); header(CMD_CHECKPOINT_SLOT, slot, id, 0); found.one(7); found.one(slot); found.one(id); break; }
    case 10: {
        name = "ADOPT_PARKED"; const uint32_t id = (chance(2) ? word() : uint32_t(any(0, 65535)));
        const int32_t length = natural(), extra[2] = {optional(), optional()};
        const bool resume = ds41::prefix_resume::adopt_has_payload(id);
        header(CMD_ADOPT_PARKED, slot, id, 0); out.put(length); if (resume) out.put(extra, 2);
        found.one(8); found.one(slot); found.one(id); found.one(uint32_t(length)); found.one(resume);
        if (resume) { found.option(extra[0]); found.option(extra[1]); }
        break;
    }
    case 11: {
        name = "EVICT_PARKED"; const int mode = int(any(0, 2)); const uint32_t tx = mode == 1 ? word() | 1u : 0u;
        header(CMD_EVICT_PARKED, slot, mode == 1 ? kEvictFlagVmmAck : mode == 2 ? kEvictFlagVerifiedVote : 0u, tx);
        found.one(9); found.one(slot); found.one(mode == 2); found.one(tx); break;
    }
    case 12: {
        name = "SAMPLE_FROM_HIDDEN"; const uint32_t position = word(); const auto it = any_samples(1, false)[0];
        header(CMD_SAMPLE_FROM_HIDDEN, slot, 1, 0); out.put(position); out.put(it);
        found.one(10); found.one(slot); found.one(position); found.sample(it); break;
    }
    case 13: { name = "CTRL_TCP_SYNC"; const uint32_t count = word(), ack = uint32_t(any(0, 1)); header(CMD_CTRL_TCP_SYNC, count, ack, 0); found.one(14); found.one(count); found.one(ack); break; }
    case 14: {
        name = "NVME_KV"; WireNvmeKvCmd it{};
        it.kind = uint32_t(any(1, 3)); it.slot = it.kind == kNvmeKvRetain ? -1 : int32_t(slot); it.uid = rng(); it.token_digest = rng(); it.now_unix = int64_t(rng());
        it.len = natural(); it.ckpt_len = natural(); it.strict_end = natural(); it.strict_chunk = natural(); it.strict_frozen = natural(); it.relaxed_end = natural();
        std::vector<WireNvmeKvLive> live;
        if (it.kind == kNvmeKvRetain) { live.resize(size_t(chance(8) ? any(1, 1024) : any(1, 9))); for (auto& its : live) its = {rng(), int64_t(rng())}; it.n_supersede = uint32_t(live.size()); }
        else { it.n_supersede = uint32_t(any(0, 4)); for (uint32_t i = 0; i < it.n_supersede; ++i) it.supersede[i] = rng(); }
        header(CMD_NVME_KV, uint32_t(it.slot), it.kind, 0); out.put(it); out.put(live.data(), live.size());
        found.one(19); found.one(it.kind); found.option(it.slot); found.wide(it.uid); found.wide(it.token_digest); found.wide(uint64_t(it.now_unix));
        for (const int32_t its : {it.len, it.ckpt_len, it.strict_end, it.strict_chunk, it.strict_frozen, it.relaxed_end}) found.one(uint32_t(its));
        const uint32_t replaced = it.kind == kNvmeKvRetain ? 0 : it.n_supersede;
        found.one(replaced); for (uint32_t i = 0; i < replaced; ++i) found.wide(it.supersede[i]);
        found.one(uint32_t(live.size())); for (const auto& its : live) { found.wide(its.uid); found.wide(uint64_t(its.last_used)); }
        break;
    }
    case 15: { name = "PREFILL_RESUME"; const uint32_t id = word() | 1u, cuts = uint32_t(any(0, 0x7ffff)) * 4; if (!ds41::prefill_slice::valid_mask(cuts)) std::exit(2); header(CMD_PREFILL_RESUME, id, cuts, 0); found.one(20); found.one(id); found.one(cuts); break; }
    case 16: {
        name = "KV_VMM_SYNC"; const Words slabs = words(size_t(chance(20) ? any(0, 16384) : any(0, 30)));
        const WireKvVmmCmd it{uint32_t(any(1, 3)), uint32_t(slabs.size()), word() | 1u, 0u, rng()};
        header(CMD_KV_VMM_SYNC, it.n_slabs, it.op, it.tx_id); out.put(it); out.put(slabs);
        found.one(21); found.one(it.op); found.one(it.tx_id); found.wide(it.floor_mib); found.list(slabs); break;
    }
    default: {
        name = "SAMPLE_FROM_HIDDEN_BATCH"; const size_t B = size_t(any(1, 64)); const Words ids = slots(B), positions = words(B); const auto samples = any_samples(B, false);
        header(CMD_SAMPLE_FROM_HIDDEN_BATCH, uint32_t(B), 0, 0); out.put(ids); out.put(positions); out.put(samples.data(), samples.size());
        found.one(22); found.list(ids); found.list(positions); found.samples(samples);
    }
    }
    Found whole;
    whole.one(1); whole.one(uint32_t(out.bytes.size())); whole.out.insert(whole.out.end(), found.out.begin(), found.out.end());
    all.add(2, out.bytes, whole.out, name);
    // Without its last word it is no message.
    out.bytes.pop_back();
    all.add(2, out.bytes, {0}, "message without its end");
}

void handshake(Requests& all) {
    const bool sparknet = chance(2);
    const HandshakePacket it{chance(4) ? word() : sparknet ? kCtrlHandshakeSparknetMagic : kCtrlHandshakeMagic, word(), word(), word()};
    Message out; out.put(it);
    const bool known = it.magic == kCtrlHandshakeMagic || it.magic == kCtrlHandshakeSparknetMagic;
    all.add(3, out.bytes, known ? Words{1, it.magic == kCtrlHandshakeSparknetMagic, it.rank, it.world_size, it.num_bound_layers} : Words{0}, "handshake");
}

// Rank 0 and a worker, with the queues between them. `broadcast_ctrl_packet` waits for the answer inside of one call.
void order(Requests& all) {
    struct Packet { bool mark; uint32_t value; bool wants; };
    const uint32_t start = chance(2) ? uint32_t(0) - uint32_t(any(0, 100)) : word();
    uint32_t sent = start, unread = 0, next = 0; bool owes = false, waiting = false, answered = false;
    ds41::ctrl::RdmaCtrlSyncState state; state.rdma_rx_seq = start;
    std::deque<uint32_t> rdma; std::deque<Packet> tcp;
    Words input{start}, done; size_t most = 0;
    const int fast = int(any(1, 10)), events = int(chance(4) ? any(100, 1500) : any(0, 100)), sends = int(any(2, 10));
    for (int i = 0; i < events; ++i) {
        const uint32_t event = any(1, 10) <= sends ? uint32_t(any(1, 10) <= fast) : uint32_t(any(2, 5));
        input.push_back(event);
        bool ack = false;
        if (event <= 1 && !waiting) {
            const auto plan = ds41::ctrl::plan_ctrl_send(true, 100, unread, event == 0);
            if (plan.use_rdma && (plan.need_credit_sync_ack || owes)) { tcp.push_back({true, sent, true}); waiting = true; }
            else if (plan.use_rdma) { rdma.push_back(next++); ++sent; ++unread; }
            else { if (plan.prepend_tcp_sync) tcp.push_back({true, sent, false}); tcp.push_back({false, next++, false}); owes = true; }
        } else if (event == 2 && answered) { unread = 0; owes = waiting = answered = false; }
        else if (event == 3 && !rdma.empty()) { done.push_back(rdma.front()); rdma.pop_front(); state.on_rdma_consumed(&ack); }
        else if (event == 4 && state.can_read_tcp() && !tcp.empty()) {
            const Packet it = tcp.front(); tcp.pop_front();
            if (it.mark) state.on_tcp_sync_marker(it.value, it.wants, &ack); else done.push_back(it.value);
        } else if (event == 5 && !waiting && rdma.empty() && tcp.empty()) { unread = 0; owes = false; }  // note_collective_sync
        answered = answered || ack;
        most = std::max(most, rdma.size());
    }
    Words found{uint32_t(most)};
    found.insert(found.end(), done.begin(), done.end());
    all.add(4, input, found, most == 48 ? "order with a full window" : "order");
    all.counts["  messages done in order"] += int(done.size());
}

// Which way one message goes. sparknet's places have 4,080 bytes, which its header says and `kCtrlMaxPayloadBytes` takes.
void way(Requests& all) {
    const uint32_t ring = uint32_t(any(0, 2)), unread = uint32_t(chance(3) ? any(46, 50) : any(0, 48)), sent = word();
    const bool forced = chance(6), owes = chance(3);
    const size_t most = ring == 2 ? 4080 : ds41::ctrl::kRdmaCtrlMaxPayloadBytes;
    const size_t bytes = chance(8) ? 0 : chance(2) ? most + any(-2, 2) : size_t(any(1, 700000));
    const auto plan = ds41::ctrl::plan_ctrl_send(ring != 0, bytes, unread, forced, most);
    Words found;
    if (plan.use_rdma) found = {uint32_t(plan.need_credit_sync_ack || owes)};
    else if (ring != 0 && unread > 0) found = {2, 1, sent};
    else found = {2, 0};
    if (ring != 0 && !plan.use_rdma && plan.prepend_tcp_sync != (unread > 0)) std::abort();
    all.add(6, {ring, uint32_t(bytes), forced, sent, ring ? unread : 0, owes}, found, plan.use_rdma ? "way over RDMA" : "way over TCP");
}

void agreement(Requests& all) {
    const int count = int(chance(12) ? any(0, 66) : any(1, 6));
    StartupAgreement base{};
    base.abi_version = uint32_t(any(1, 9)); base.world_size = uint8_t(count); base.max_slots = uint8_t(any(1, 64)); base.max_graph_m = uint16_t(any(1, 512));
    base.kv_pool_tokens = uint32_t(any(1, 4000000)); base.flags = word() & ds41::kStartupFlagsValidMask & ~ds41::STARTUP_FLAG_SHARDED_EMBED & ~ds41::STARTUP_FLAG_EMBED_REPLICATED;
    if (chance(4) == false) { base.flags |= ds41::STARTUP_FLAG_EMBED_REPLICATED; base.max_model_len = uint32_t(any(1, 1048576)); base.engram_meta_digest = rng() | 1; }
    base.pack_digest_u64 = rng(); base.binary_digest_u64 = rng(); base.engram_digest_u64 = rng();
    if (base.flags & ds41::STARTUP_FLAG_GLP_ENABLED) base.glp_digest_u64 = rng() | 1;
    std::vector<StartupAgreement> ranks(size_t(count), base);
    const auto change = [&](StartupAgreement& it) {
        const uint32_t limits[] = {0, 1, 64, 65, 255, 65535, 1048576, 1048577, 838859519, 838859520, 838860800, INT32_MAX, 1u << 31, UINT32_MAX, word()};
        const uint32_t value = limits[any(0, 14)];
        switch (any(0, 12)) {
        case 0: it.abi_version = value; break; case 1: it.world_size = uint8_t(value); break; case 2: it.max_slots = uint8_t(value); break;
        case 3: it.max_graph_m = uint16_t(value); break; case 4: it.max_model_len = value; break; case 5: it.kv_pool_tokens = value; break;
        case 6: if (chance(3)) it.reserved = value; break; case 7: it.flags ^= 1u << any(0, 31); break; case 8: it.engram_meta_digest = chance(2) ? 0 : rng(); break;
        case 9: it.pack_digest_u64 ^= 1ull << any(0, 63); break; case 10: it.glp_digest_u64 = chance(2) ? 0 : rng(); break;
        case 11: it.binary_digest_u64 ^= 1ull << any(0, 63); break; default: it.engram_digest_u64 ^= 1ull << any(0, 63);
        }
    };
    if (count && chance(3)) { change(base); for (auto& it : ranks) it = base; }  // The same in all.
    for (int64_t changes = chance(2) ? any(1, 3) : 0; count && changes > 0; --changes) change(ranks[size_t(any(0, count - 1))]);
    std::string report;
    const bool starts = ds41::verify_cluster_agreement(ranks.data(), count, &report);
    uint32_t problems = starts ? 0 : 1;
    for (size_t at = report.find("; rank "); at != std::string::npos; at = report.find("; rank ", at + 1)) ++problems;
    bool reserved = false;
    for (const auto& it : ranks) reserved = reserved || it.reserved != 0;
    if (reserved && starts) std::exit(2);
    Message out; out.put(ranks.data(), ranks.size());
    all.add(5, out.bytes, reserved ? Words{0} : count == 0 || count > 64 ? Words{1} : Words{2, problems},
            starts ? "agreement that starts" : reserved ? "agreement with a reserved word" : "agreement that doesn't start");
}

Words run(char** command, const Words& input) {
    char in[] = "/tmp/wire-in-XXXXXX", out[] = "/tmp/wire-out-XXXXXX";
    const int in_file = mkstemp(in), out_file = mkstemp(out);
    if (in_file < 0 || out_file < 0) { std::perror("mkstemp"); std::exit(2); }
    unlink(in); unlink(out);
    const char* rest = reinterpret_cast<const char*>(input.data());
    for (size_t left = input.size() * 4; left > 0;) {
        const ssize_t count = write(in_file, rest, left);
        if (count <= 0) { std::perror("write"); std::exit(2); }
        rest += count; left -= size_t(count);
    }
    lseek(in_file, 0, SEEK_SET);
    const pid_t child = fork();
    if (child == 0) { dup2(in_file, 0); dup2(out_file, 1); execvp(command[0], command); _exit(127); }
    int status = 0;
    waitpid(child, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { std::printf("[FAIL] the program ended with %d\n", status); std::exit(1); }
    Words output(size_t(lseek(out_file, 0, SEEK_END)) / 4);
    char* to = reinterpret_cast<char*>(output.data());
    for (size_t at = 0; at < output.size() * 4;) {
        const ssize_t count = pread(out_file, to + at, output.size() * 4 - at, off_t(at));
        if (count <= 0) { std::perror("read"); std::exit(2); }
        at += size_t(count);
    }
    return output;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s COUNT SEED PROGRAM [ARG...]\n", argv[0]); return 2; }
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    std::map<std::string, int> counts;
    for (int left = std::atoi(argv[1]); left > 0; left -= 1000) {
        Requests all;
        for (int turn = 0; turn < std::min(left, 1000); ++turn) { trailer(all); message(all); handshake(all); order(all); way(all); agreement(all); }
        const Words output = run(argv + 3, all.input);
        size_t at = 0;
        for (size_t i = 0; i < all.expected.size(); ++i) {
            const size_t size = at < output.size() ? output[at] : 0;
            const Words found(output.begin() + std::min(at + 1, output.size()), output.begin() + std::min(at + 1 + size, output.size()));
            if (found != all.expected[i]) {
                std::printf("[FAIL] request %zu, %s: %zu words for %zu\n", i, all.names[i].c_str(), found.size(), all.expected[i].size());
                for (size_t j = 0; j < std::max(found.size(), all.expected[i].size()); ++j)
                    if (j >= found.size() || j >= all.expected[i].size() || found[j] != all.expected[i][j]) {
                        std::printf("  first at word %zu: %lld for %lld\n", j, j < found.size() ? (long long)found[j] : -1, j < all.expected[i].size() ? (long long)all.expected[i][j] : -1);
                        break;
                    }
                return 1;
            }
            at += 1 + size;
        }
        if (at != output.size()) { std::printf("[FAIL] %zu words more\n", output.size() - at); return 1; }
        for (const auto& [name, count] : all.counts) counts[name] += count;
    }
    std::printf("[PASS]\n");
    for (const auto& [name, count] : counts) std::printf("%9d %s\n", count, name.c_str());
}
