// Compares `engram` with the C++ that it replaces, by way of the program `engram_run`, or `engram_table` of
// `mover-engram`. DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   g++ -std=c++20 -O2 -I$DS41 -I$DS41/include tests/engram_diff.cpp -o engram_diff && ./engram_diff COUNT SEED

//
// The hash, the places by a header, the runs, the cache, its size and the drafts are asked of the original's own
// functions. Places without a header and who gets a row of a prompt are lines of `src/engine/07_engram_store.cuh`,
// which needs CUDA; they are copied here with their numbers. Nothing in the original answers what `once`, `passes` and
// `turn` do in one place, so for these the other side is written here.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include "ds41_config.h"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_prewarm.hpp"
#include "ds41_engram_uring.hpp"
// What the hash reads from its file is private.
#define class struct
#define private public
#include "ds41_engram_hash_exact.hpp"
#undef private
#undef class

namespace {
using namespace ds41;
using namespace ds41::engram;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
void put(Words& out, uint64_t value) { out.push_back(uint32_t(value)); out.push_back(uint32_t(value >> 32)); }
[[noreturn]] void stop(const std::string& why) { fprintf(stderr, "%s\n", why.c_str()); exit(1); }

Words in, got;
size_t at = 0;
// For each question, what looks at its answer.
std::vector<std::pair<const char*, std::function<void()>>> checks;
const char* now = "";
uint32_t word() {
    if (at >= got.size()) stop(std::string(now) + ": the answer is too short");
    return got[at++];
}
uint64_t longer() { const uint64_t low = word(); return low | uint64_t(word()) << 32; }
void same(uint64_t mine, uint64_t theirs, const char* what) {
    if (mine != theirs)
        stop(std::string(now) + ": " + what + " is " + std::to_string(mine) + ", and in the original "
            + std::to_string(theirs));
}

size_t hashed = 0, refused = 0, placed = 0, joined = 0, looked = 0, hits = 0, sent = 0;

// ## The hash

using Metadata = ExactHash::Metadata;

// The constants of the released model, as `pack/export_engram_hash_1214.py` has them in `frozen_fixture`.
const uint64_t factors[8] = {76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261,
    51510806800915, 30921347202721, 82619226485591};
const uint32_t primes[48] = {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189,
    16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381, 16000393, 16000399,
    16000403, 16000409, 16000447, 16000463, 16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609,
    16000627, 16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
    16000813, 16000819, 16000841, 16000877, 16000879, 16000889};

std::unique_ptr<Metadata> metadata(bool real) {
    auto m = std::make_unique<Metadata>();
    std::memcpy(m->magic, "DS41EGH1", 8);
    m->version = 1; m->vocab = kVocabSize; m->compressed_vocab = kEngramCompressedVocab;
    m->layers[0] = kEngramLayers[0]; m->layers[1] = kEngramLayers[1];
    for (int li = 0; li < 2; ++li) {
        for (int i = 0; i < 4; ++i) m->multipliers[li][i] = real ? factors[4 * li + i] : rng() | 1;
        uint32_t from = 0;
        for (int r = 0; r < 24; ++r) {
            m->primes[li][r] = real ? primes[24 * li + r] : uint32_t(1 + below(below(4) ? 170'000'000 : 3));
            m->offsets[li][r] = from;
            from += m->primes[li][r];
        }
    }
    // As many tokens share a name as in the released model.
    uint32_t next = 0;
    for (uint32_t t = 0; t < kVocabSize; ++t) {
        const uint32_t left = uint32_t(kVocabSize) - t, new_ones = kEngramCompressedVocab - next;
        m->token_map[t] = next == 0 || below(left) < new_ones ? next++ : uint32_t(below(next));
    }
    m->compressed_pad_id = m->token_map[kEngramPadTokenId];
    return m;
}

void ask_hash(bool real, size_t count) {
    auto hash = std::make_shared<ExactHash>();
    hash->meta_ = metadata(real);
    for (int li = 0; li < 2; ++li) {
        const Metadata& m = *hash->meta_;
        in.insert(in.end(), {0, kVocabSize});
        in.insert(in.end(), m.token_map, m.token_map + kVocabSize);
        in.push_back(kEngramCompressedVocab);
        for (uint64_t factor : m.multipliers[li]) put(in, factor);
        in.insert(in.end(), m.primes[li], m.primes[li] + 24);
        in.insert(in.end(), m.offsets[li], m.offsets[li] + 24);
        put(in, uint64_t(m.offsets[li][23]) + m.primes[li][23]);
        in.push_back(uint32_t(count));
        std::vector<std::array<int64_t, 4>> fours(count);
        for (auto& four : fours) for (auto& token : four) {
            token = int64_t(below(20) ? below(kVocabSize) : below(3) ? below(4) : kVocabSize - 3 + below(5));
            if (!below(500)) token = 0xffffffff;
            in.push_back(uint32_t(token));
        }
        checks.push_back({"hash", [=] {
            same(word(), 1, "names"); same(word(), 1, "heads");
            for (const auto& four : fours) {
                uint64_t rows[24];
                const bool found = hash->row_ids(li, four.data(), rows);
                same(word(), found, "whether there are rows");
                ++(found ? hashed : refused);
                if (found) for (uint64_t row : rows) same(longer(), row, "a row");
            }
        }});
    }
}

// Whether broken files are refused for the same reasons.
void ask_metadata() {
    auto m = metadata(true);
    const uint64_t what = below(7);
    uint32_t& name = m->token_map[3 + below(kVocabSize - 3)];
    if (what == 1) name = uint32_t(below(kEngramCompressedVocab + 2));
    if (what == 2) std::swap(name, m->token_map[3 + below(kVocabSize - 3)]);
    if (what == 3) name = 0xffffffff;
    if (what == 4) m->token_map[kVocabSize - 1] = kEngramCompressedVocab;
    m->compressed_pad_id = m->token_map[kEngramPadTokenId];
    const auto* bytes = reinterpret_cast<const uint8_t*>(m.get());
    m->sha256 = ds41::engram_pw::detail::sha256_bytes(bytes, offsetof(Metadata, sha256));
    const char* reason = ExactHash::validate(*m);
    if (reason && !strstr(reason, "map") && !strstr(reason, "vocabulary")) stop(std::string("refused: ") + reason);
    in.insert(in.end(), {0, kVocabSize});
    in.insert(in.end(), m->token_map, m->token_map + kVocabSize);
    in.push_back(kEngramCompressedVocab);
    for (int i = 0; i < 4; ++i) put(in, m->multipliers[0][i]);
    // The hash of the constants says for the original that they are right. Here the heads themselves are looked at.
    uint32_t* heads = what == 5 ? m->primes[0] : m->offsets[0];
    const bool broken = what >= 5;
    if (broken) heads[below(24)] = below(2) ? 0xffffffff : uint32_t(below(16'000'000)) + 1;
    in.insert(in.end(), m->primes[0], m->primes[0] + 24);
    in.insert(in.end(), m->offsets[0], m->offsets[0] + 24);
    put(in, 384'006'168);
    in.push_back(0);
    checks.push_back({"metadata", [reason, broken] {
        same(word(), reason == nullptr, "whether the names are right");
        same(word(), !broken, "whether the heads are right");
        refused += reason || broken;
    }});
}

// ## Places

void ask_places(size_t count) {
    const bool header = below(2);
    const uint64_t total = header ? 0 : below(2) ? 384'006'168 : 4 + below(1000);
    std::vector<uint32_t> owners;
    std::vector<uint64_t> rows;
    BalancedShardHeaderV2 headers[4];
    if (header) {
        // Four heads have an owner each, so that no rank is without one.
        for (uint32_t h = 0; h < 24; ++h) {
            owners.push_back(below(2) ? h % 4 : h < 4 ? h : uint32_t(below(4)));
            rows.push_back(below(2) ? primes[h] : 1 + below(50));
        }
    } else {
        // `store:292` to `:297`.
        const uint64_t part = (total + 4 - 1u) / 4;
        for (uint32_t rank = 0; rank < 4; ++rank) {
            const uint64_t from = std::min(rank * part, total), end = std::min((rank + 1) * part, total);
            owners.push_back(rank); rows.push_back(end - from);
        }
        in.push_back(2); put(in, total);
        checks.push_back({"quarters", [rows] { for (uint64_t each : rows) same(longer(), each, "a quarter"); }});
    }
    std::array<uint64_t, 4> has{};
    uint64_t all = 0;
    for (uint32_t rank = 0; rank < 4; ++rank) {
        auto& h = headers[rank];
        h.layer_id = 1; h.rank = rank;
        uint64_t global = 0, local = 0;
        for (size_t p = 0; p < owners.size(); ++p) {
            if (header) {
                h.head_owner[p] = uint8_t(owners[p]); h.head_global_start[p] = global; h.head_num_rows[p] = rows[p];
                h.head_local_start[p] = owners[p] == rank ? local : kBalancedHeadNotOwned;
            }
            global += rows[p];
            if (owners[p] == rank) local += rows[p];
        }
        h.total_rows = all = global; h.local_rows = has[rank] = local;
        if (header) {
            uint8_t page[4096];
            BalancedShardHeaderV2 read;
            encode_balanced_shard_header_v2(h, page);
            const uint64_t size = 4096 + (local + 14) / 15 * 4096;
            if (!decode_balanced_shard_header_v2(page, read) ||
                !validate_balanced_shard_header_v2(read, 1, rank, 4, size)
                || validate_balanced_shard_header_v2(read, 1, rank, 4, size - 1))
                stop("the original doesn't read its own header");
        }
    }
    in.push_back(1); in.push_back(uint32_t(owners.size())); in.insert(in.end(), owners.begin(), owners.end());
    for (uint64_t each : rows) put(in, each);
    in.push_back(header ? 4096 : 0); in.push_back(uint32_t(count));
    std::vector<uint64_t> asked;
    for (size_t i = 0; i < count; ++i) {
        uint64_t row = below(all + 2);
        if (below(3) == 0) {
            row = 0;
            for (uint64_t p = below(owners.size() + 1); p-- > 0;) row += rows[p];
            row -= row && below(2);
        }
        asked.push_back(row); put(in, row);
    }
    const uint64_t part = (total + 3) / 4;
    const std::array<BalancedShardHeaderV2, 4> all_headers = {headers[0], headers[1], headers[2], headers[3]};
    checks.push_back({"places", [=] {
        const uint64_t start = header ? 4096 : 0;
        same(word(), 1, "whether the pieces fit");
        for (uint64_t each : has) {
            same(longer(), each, "how many rows a rank has");
            same(longer(), start + (each + kRowsPerPackedPage - 1) / kRowsPerPackedPage * kPageBytes, "the size");
        }
        for (uint64_t row : asked) {
            // `map_owned_packed4k_row`, asked for each rank and each head.
            uint32_t found = 0, owner = 0;
            uint64_t local = 0;
            for (uint32_t rank = 0; rank < 4; ++rank) {
                if (header) {
                    uint64_t here;
                    for (uint32_t h = 0; h < 24; ++h)
                        if (balanced_shard_v2_map_row(all_headers[rank], h, row, here)) {
                            ++found, owner = rank, local = here;
                        }
                } else if (row >= std::min(rank * part, total) && row < std::min((rank + 1) * part, total)) {
                    ++found, owner = rank, local = row - rank * part;
                }
            }
            same(word(), found, "whether the row is there");
            if (!found) { ++refused; continue; }
            ++placed;
            same(word(), owner, "the owner"); same(longer(), local, "the row in the file");
            same(longer(), start + packed_row_file_offset(local), "the place in the file");
        }
    }});
}

void ask_too_many() {
    in.insert(in.end(), {1, 3, 0, 1, 2});
    const uint64_t first = 4294967296 - below(3), more = below(3);
    put(in, first); put(in, more); put(in, 0);
    in.insert(in.end(), {0, 0});
    checks.push_back({"too many rows", [=] {
        const bool fits = first + more <= 4294967296;
        same(word(), fits, "whether the pieces fit");
        if (fits) at += 16; else ++refused;
    }});
}

// ## Equal rows

void ask_once() {
    const size_t count = below(below(2) ? 8 : 300);
    const uint64_t kinds = 1 + below(below(2) ? 5 : 1000);
    std::vector<uint64_t> rows, first;
    std::vector<uint32_t> places;
    std::unordered_map<uint64_t, uint32_t> seen;
    in.insert(in.end(), {3, uint32_t(count)});
    for (size_t i = 0; i < count; ++i) {
        rows.push_back(below(kinds) * 0x100000001); put(in, rows.back());
        auto [it, fresh] = seen.emplace(rows.back(), uint32_t(first.size()));
        if (fresh) first.push_back(rows.back());
        places.push_back(it->second);
    }
    checks.push_back({"once", [=] {
        same(word(), first.size(), "how many differ");
        for (uint64_t row : first) same(longer(), row, "a row");
        same(word(), places.size(), "how many are asked for");
        for (uint32_t place : places) same(word(), place, "a place");
    }});
}

// ## Runs

void ask_runs() {
    const size_t count = below(below(3) ? 40 : 700);
    const uint64_t gaps = 1 + below(below(2) ? 4 : 60), dense = 1 + below(12);
    std::vector<CoalescedPageTask> tasks(count);
    std::vector<uint64_t> pages;
    uint64_t page = below(1 << 20);
    for (size_t i = 0; i < count; ++i) {
        page += below(dense) ? below(2) : below(gaps);
        pages.push_back(page);
        tasks[i].page_offset = page * 4096;
        tasks[i].raw_idx = uint32_t(i);
        tasks[i].in_page = uint16_t(264 * below(15));
    }
    in.insert(in.end(), {4, uint32_t(count)});
    for (uint64_t each : pages) put(in, each);
    std::shuffle(tasks.begin(), tasks.end(), rng);
    EngramCoalescingPlan plan;
    // The store passes what its reader takes at most, and not the default of `build`: `store:2022` and `:2781`.
    if (!plan.build(tasks.data(), count, kDefaultMdtsBytes, kDefaultCoalesceGapPages))
        stop("the original refuses to join pages");
    checks.push_back({"runs", [runs = plan.runs()] {
        same(word(), 1, "whether the pages are in order");
        same(word(), runs.size(), "how many runs there are");
        for (const auto& run : runs) {
            same(longer(), run.file_offset / 4096, "the first page"); same(longer(), run.byte_len / 4096, "the pages");
            ++joined;
        }
    }});
}

void ask_disorder() {
    in.insert(in.end(), {4, 3}); put(in, 5); put(in, below(2) ? 4 : 1ull << 32); put(in, 9);
    checks.push_back({"disorder", [] { same(word(), 0, "whether the pages are in order"); ++refused; }});
}

// ## The cache

void ask_cache() {
    const size_t room = 1 + below(below(2) ? 4 : 200), batches = 1 + below(40);
    const uint64_t kinds = 1 + below(3 * room);
    auto cache = std::make_shared<SessionEngramReplayCache>();
    if (!cache->init(8, 1 << 20, false, room) || cache->capacity() != room || cache->num_shards() != 1)
        stop("the original makes no cache of this size");
    auto memory = std::make_shared<std::vector<uint64_t>>(room, ~0ull);
    in.insert(in.end(), {5, uint32_t(room), uint32_t(batches)});
    for (size_t b = 0; b < batches; ++b) {
        std::vector<uint64_t> rows(below(room + 1));
        in.push_back(uint32_t(rows.size()));
        for (auto& row : rows) row = below(kinds), put(in, row);
        checks.push_back({"cache", [=] {
            // First all are looked up, and then the missing ones are put in: `resolve_and_fetch_owned_rows`.
            std::vector<uint64_t> missing;
            same(word(), rows.size(), "how many are looked up");
            for (uint64_t row : rows) {
                EngramKey key; key.layer_id = 1; key.ngram_hash = row;
                uint64_t bytes = 0;
                const bool there = cache->lookup(key, &bytes, 8);
                const uint32_t slot = word();
                ++looked; hits += there;
                same(slot != 0, there, "whether the row is there");
                if (there) {
                    same((*memory)[slot - 1], row, "the row in the slot");
                    same(bytes, row, "the original's row");
                }
                else if (std::find(missing.begin(), missing.end(), row) == missing.end()) missing.push_back(row);
            }
            same(word(), missing.size(), "how many are put in");
            std::set<uint32_t> slots;
            for (uint64_t row : missing) {
                EngramKey key; key.layer_id = 1; key.ngram_hash = row;
                if (!cache->insert(key, &row, 8)) stop("the original doesn't keep a row");
                const uint32_t slot = word();
                if (slot >= room || !slots.insert(slot).second) stop("a slot that isn't there, or given twice");
                (*memory)[slot] = row;
            }
        }});
    }
}

// ## Who gets what

void ask_share(uint32_t most) {
    const bool whole = below(4) == 0;
    const bool halves = !whole && below(2);
    // The original only halves passes whose first half can be shared out evenly.
    const uint32_t ma = halves ? 4 * (1 + uint32_t(below(most / 8))) : 0, M = ma + 1 + uint32_t(below(most / 2));
    std::vector<uint32_t> owners(24 * size_t(M));
    in.insert(in.end(), {6, M, halves ? ma : M, whole, uint32_t(owners.size())});
    for (auto& owner : owners) in.push_back(owner = uint32_t(below(4)));
    checks.push_back({"share", [=] {
        // `store:2355` to `:2378`.
        const uint32_t stride_u32 = (M + 3) / 4, ma_sp_u32 = ma / 4, mb_sp_stride_u32 = ((M - ma) + 3) / 4;
        std::vector<uint32_t> expected[4][4];
        for (uint32_t index = 0; index < owners.size(); ++index) {
            const uint32_t tok_m = index / 24;
            uint32_t q;
            if (!halves) q = tok_m / stride_u32;
            else if (tok_m < ma) q = tok_m / ma_sp_u32;
            else q = (tok_m - ma) / mb_sp_stride_u32;
            for (uint32_t to = 0; to < 4; ++to) if (whole || to == q) expected[owners[index]][to].push_back(index);
        }
        for (const auto& from : expected) for (const auto& to : from) {
            same(word(), to.size(), "how many rows are sent");
            for (uint32_t index : to) same(word(), index, "a row that is sent"), ++sent;
        }
    }});
}

// ## Passes, and what comes ahead

void ask_passes() {
    const size_t calls = 1 + below(30);
    in.insert(in.end(), {7, uint32_t(calls)});
    struct Call { uint32_t kind, late, rows, next; };
    std::vector<Call> all(calls);
    for (auto& call : all) {
        const uint64_t rows = below(3) ? below(400) : below(3) * 0x7fffffff;
        call = {uint32_t(below(4)), uint32_t(below(2)), uint32_t(rows), uint32_t(below(4) != 0)};
        if (call.kind == 0) in.insert(in.end(), {0, call.rows});
        else if (call.kind == 2) in.push_back(2);
        else in.insert(in.end(), {1, call.late, call.rows, call.next});
    }
    checks.push_back({"passes", [=] {
        bool runs = false;
        uint64_t rows = 0, done[2] = {0, 0};
        for (const auto& call : all) {
            if (call.kind == 0) {
                same(word(), !runs, "whether a prompt begins");
                if (!runs) runs = true, rows = call.rows, done[0] = done[1] = 0;
            } else if (call.kind == 2) {
                same(word(), runs, "whether a prompt ended"); runs = false;
            } else if (runs && call.next && call.rows && done[call.late] + call.rows <= rows) {
                same(word(), done[call.late] != 0, "whether the rows are there already");
                if (done[call.late]) same(word(), done[call.late], "where they are");
                done[call.late] += call.rows;
            } else {
                same(word(), call.rows >= 1 && call.rows <= 192 ? 2 : 3, "whether it is a decode pass");
            }
        }
    }});
}

void ask_small() {
    const uint32_t late = uint32_t(below(2)), busy = uint32_t(below(2));
    const uint32_t passes = uint32_t(below(3)), ahead = uint32_t(below(3)), chunk = uint32_t(below(3));
    in.insert(in.end(), {8, late, busy, passes, ahead, chunk});
    checks.push_back({"turn", [=] {
        same(word(), late && busy ? 2 : passes ? 0 : ahead ? 1 : chunk && !busy ? 3 : 2, "the turn");
    }});
    const uint32_t streams = uint32_t(below(40)), depth = uint32_t(below(12));
    in.insert(in.end(), {9, streams, depth});
    checks.push_back({"drafts", [=] {
        same(word(), ds41::engram_dpf::select_draft_pf_k_cap(int(streams ? streams : 1), int(depth)), "the depth");
    }});
    const uint64_t later = below(2) ? 0 : below(5000);
    const uint64_t available = below(2) ? below(130'000) : later + 8000 + below(2600);
    in.push_back(10); put(in, available); put(in, later);
    checks.push_back({"budget", [=] {
        // `store:438` with the floors that `src/engine/14_c_api.cuh:638` finds without any variable.
        same(longer(), ds41::engram_pw::compute_safe_engram_cache_mib(available, later, 9216,
            ds41::engram_pw::kMaxAutoCacheMiB, ds41::engram_pw::kMinSafeCacheMiB, 8192), "the size of the cache");
    }});
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) stop("engram_diff COUNT SEED PROGRAM");
    const size_t count = std::stoull(argv[1]);
    rng.seed(std::stoull(argv[2]));
    ask_hash(true, 20 * count);
    for (size_t i = 0; i < 3; ++i) ask_hash(false, 2 * count);
    for (size_t i = 0; i < 24; ++i) ask_metadata();
    for (size_t i = 0; i < count; ++i) {
        ask_places(20); ask_too_many(); ask_once(); ask_runs(); ask_disorder(); ask_cache(); ask_passes(); ask_small();
        if (i % 8 == 0) ask_share(i % 64 ? 40 : 2000);
    }
    const std::string base = "/tmp/engram_diff." + std::to_string(getpid()),
        command = std::string(argv[3]) + " < " + base + ".in > " + base + ".out";
    FILE* file = fopen((base + ".in").c_str(), "wb");
    if (!file || fwrite(in.data(), 4, in.size(), file) != in.size() || fclose(file) != 0)
        stop("can't write the questions");
    if (system(command.c_str()) != 0) stop("the program fails");
    file = fopen((base + ".out").c_str(), "rb");
    if (!file) stop("no answer");
    fseek(file, 0, SEEK_END);
    got.resize(size_t(ftell(file)) / 4);
    rewind(file);
    if (fread(got.data(), 4, got.size(), file) != got.size()) stop("can't read the answers");
    fclose(file);
    for (const char* end : {".in", ".out"}) remove((base + end).c_str());
    for (const auto& [name, check] : checks) { now = name; check(); }
    if (at != got.size()) stop("the answer is too long");
    printf("the same: %zu questions, with %zu fours hashed, %zu rows placed, %zu runs, %zu looks into a cache with %zu "
        "hits, %zu rows sent, %zu refusals\n", checks.size(), hashed, placed, joined, looked, hits, sent, refused);
}
