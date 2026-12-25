// Compares `reads` with the C++ that it replaces, by way of the program `reads_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   g++ -std=c++20 -O2 -I$DS41/include tests/reads_diff.cpp -o reads_diff && ./reads_diff COUNT SEED ./reads_run
//
// `split_requests_for_mdts`, `validate_o_direct_requests`, `pad_count_mod8` and `CqeBatchTracker` are the C++ itself. That a
// read stays in the buffer is `is_in_slab_locked` there, a private member, so `split` below repeats it.
#include "ds41_engram_uring.hpp"
#include "ds41_pack.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace ds41::engram;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
void put(Words& out, uint64_t value) { out.push_back(uint32_t(value)); out.push_back(uint32_t(value >> 32)); }

size_t cuts = 0, refused = 0, pieces_seen = 0, batches = 0, good = 0, bad_answers = 0;

void split(Words& in, Words& out) {
    static const uint32_t sizes[] = {4096, 8192, 131072, 131072, 131072, 12288, 0, 6000, 1u << 20};
    const uint32_t most = sizes[below(9)];
    const uint64_t room = 4096 * (1 + below(2048)) + (below(20) ? 0 : below(4096));
    const uint32_t count = below(8);
    in.insert(in.end(), {0, most}); put(in, room); in.push_back(count);
    // The C++ never follows the pointer here.
    uint8_t* const buffer = reinterpret_cast<uint8_t*>(uintptr_t(1) << 40);
    std::vector<ReadRequest> asked;
    bool inside = true;
    const bool odd = below(3) == 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t len = 4096 * below(below(3) ? 12 : 200);
        uint64_t to = 4096 * below(room / 4096 + 1), from = 4096 * below(uint64_t(1) << (below(4) ? 30 : 52));
        if (!odd && to + len > room) to = len > room ? 0 : 4096 * ((room - len) / 4096), len = len > room ? 4096 : len;
        if (odd) switch (below(8)) {
            case 0: len += below(4096); break;
            case 1: to += below(4096); break;
            case 2: from += below(4096); break;
            case 3: from = ~uint64_t(0) - 4095 - 4096 * below(20); break;
            case 4: len = ~uint32_t(0) - 4095; break;
        }
        put(in, from); put(in, to); in.push_back(len);
        asked.push_back({from, buffer + to, len});
        inside = inside && (len == 0 || (len <= room && to <= room - len));
    }
    std::vector<ReadSegment> pieces;
    ++cuts;
    if (!inside || !validate_o_direct_requests(asked.data(), count) || !split_requests_for_mdts(asked.data(), count, most, pieces)) {
        ++refused;
        out.push_back(0);
        return;
    }
    out.push_back(1); out.push_back(pieces.size());
    pieces_seen += pieces.size();
    for (const ReadSegment& piece : pieces) {
        put(out, piece.file_offset); put(out, uint64_t(static_cast<uint8_t*>(piece.dst_buf) - buffer)); out.push_back(piece.byte_len);
    }
}

void hear(Words& in, Words& out) {
    const uint32_t count = below(20), fillers = below(2) ? pad_count_mod8(count, 256) : below(3);
    const uint64_t first = below(4) ? 1 + below(1000) : kPadTag - count - below(3);
    in.push_back(2); put(in, first); in.insert(in.end(), {fillers, count});
    detail::CqeBatchTracker batch;
    batch.reset(first, count, fillers);
    std::vector<std::pair<uint64_t, uint32_t>> answers;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t len = below(20) ? 4096 * (1 + below(32)) : uint32_t(rng());
        in.push_back(len);
        batch.set_expected_len(i, len);
        answers.push_back({first + i, len});
    }
    for (uint32_t i = 0; i < fillers; ++i) answers.push_back({kPadTag, 4096});
    std::shuffle(answers.begin(), answers.end(), rng);
    // Half of the batches have something wrong: short, failed, foreign, doubled or missing answers.
    if (below(2)) for (uint32_t left = 1 + below(3); left; --left) {
        const size_t at = answers.empty() ? 0 : below(answers.size());
        switch (below(6)) {
            case 0: if (!answers.empty()) answers[at].second -= 1 + below(4096); break;
            case 1: if (!answers.empty()) answers[at].second = uint32_t(-5); break;
            case 2: answers.insert(answers.begin() + at, {below(2) ? first + count + below(3) : first - 1 - below(3), 4096}); break;
            case 3: if (!answers.empty()) answers.push_back(answers[at]); break;
            case 4: if (!answers.empty()) answers.erase(answers.begin() + at); break;
            case 5: answers.insert(answers.begin() + at, {kPadTag, 4096}); break;
        }
    }
    in.push_back(answers.size());
    uint64_t bytes = 0;
    using Outcome = detail::CqeBatchTracker::CqeOutcome;
    for (const auto& [name, got] : answers) {
        put(in, name); in.push_back(got);
        const Outcome what = batch.record_cqe(name, int32_t(got), bytes);
        out.push_back(what == Outcome::MatchedOk ? 0 : what == Outcome::MatchedIoError ? 1 : what == Outcome::PadIgnored ? 2 : 3);
        bad_answers += out.back() % 2;
    }
    const bool over = batch.total_completed() == count + fillers;
    const bool fine = batch.all_seen(count, fillers) && !batch.any_io_error() && !batch.poison_required();
    out.push_back(over); out.push_back(fine);
    ++batches; good += fine;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in, wanted;
    std::vector<size_t> ends;
    // On the two partitions the mover supports, compare with the short W2 dispatch in
    // src/runtime/26_moe.cuh at H = 5120. Reject other partitions here, before dispatch.
    const Words widths = {0, 1, 288, 512, 575, 576, 577, 768, 1151, 1152, 1153, 2304,
                          0x40000240u, 0x80000480u, ~uint32_t(0)};
    for (uint32_t ranks : Words{0, 1, 2, 3, 4, 5, 8, ~uint32_t(0)}) {
        for (uint32_t inner : widths) {
            in.insert(in.end(), {9, ranks, inner});
            uint32_t kernel = 0;
            if ((ranks == 2 || ranks == 4) && uint64_t(ranks) * inner == 2304) {
                if (inner == 576) kernel = 2; // rt_moe_tc_decode_w2_fast576_kernel
                else if (inner > 576) kernel = 1; // rt_moe_exact1214_w2_kernel
            }
            wanted.push_back(kernel);
            ends.push_back(wanted.size());
        }
    }
    // bind_experts_with_prefix tracks hybrid scales per matrix. The mover requires one
    // encoding across all three matrices of every expert. Count each kind independently.
    const auto scales = [&](uint32_t experts, const Words& kinds) {
        in.insert(in.end(), {8, experts, uint32_t(kinds.size())});
        in.insert(in.end(), kinds.begin(), kinds.end());
        const uint64_t need = uint64_t(experts) * 3;
        uint32_t answer = 0;
        if (need && kinds.size() == need) {
            if (uint64_t(std::count(kinds.begin(), kinds.end(), ds41::pack::DTYPE_F8_E8M0)) == need) answer = 1;
            if (uint64_t(std::count(kinds.begin(), kinds.end(), ds41::pack::DTYPE_SCALE_HYB)) == need) answer = 2;
        }
        wanted.push_back(answer);
        ends.push_back(wanted.size());
    };
    scales(0, {});
    scales(0, {3, 3, 3});
    scales(1, {});
    scales(1, {3});
    scales(1, {5, 5});
    scales(1, {3, 3, 3, 3});
    scales(1, Words(6, 5));
    scales(2, {3, 3, 3});
    scales(1, {3, 3, 3});
    scales(1, {5, 5, 5});
    scales(2, Words(6, 3));
    scales(2, Words(6, 5));
    scales(2, {3, 3, 3, 5, 5, 5});
    scales(1, {5, 3, 5});
    scales(1, {3, 4, 3});
    scales(1, {4, 4, 4});
    scales(~uint32_t(0), {5, 5, 5});
    scales(0x55555556u, {3, 3}); // Three times this count wraps to two in 32 bits.
    scales(384, Words(384 * 3, 3));
    Words layer(384 * 3, 5);
    scales(384, layer);
    layer.back() = 3;
    scales(384, layer);
    layer.back() = ~uint32_t(0);
    scales(384, layer);
    // Walk to the next tensor boundary in wide arithmetic so neither padding nor size can wrap.
    const auto place = [&](uint64_t end, uint64_t bytes, uint64_t room) {
        in.push_back(7); put(in, end); put(in, bytes); put(in, room);
        unsigned __int128 begin = end;
        while (begin % 256) ++begin;
        const auto after = begin + bytes;
        const bool fits = bytes && after <= room;
        wanted.push_back(fits);
        if (fits) { put(wanted, uint64_t(begin)); put(wanted, uint64_t(after)); }
        ends.push_back(wanted.size());
    };
    const uint64_t last = ~uint64_t(0);
    place(0, 0, 0);
    place(256, 0, 512);
    place(0, 1, 1);
    place(1, 1, 255);
    place(255, 1, 256);
    place(255, 1, 257);
    place(256, 1, 257);
    place(257, 1, 256);
    place(257, 1, 513);
    place(87936, 5898240, 5986304);
    place(87936, 5898240, 5986303);
    place((1ull << 32) - 1, 1ull << 32, 1ull << 33);
    place(0, last, last);
    place(1, last, last);
    place(last - 255, 255, last);
    place(last - 255, 256, last);
    place(last - 254, 1, last);
    place(last, 1, last);
    // Find the smallest admissible eviction count by trying all available counts.
    for (uint32_t room = 0; room <= 4; ++room)
        for (uint32_t used = 0; used <= 5; ++used)
            for (uint32_t misses = 0; misses <= 5; ++misses)
                for (uint32_t spare = 0; spare <= 5; ++spare) {
                    in.insert(in.end(), {6, room, used, misses, spare});
                    auto at = wanted.size();
                    wanted.push_back(0);
                    if (used <= room && spare <= used)
                        for (uint32_t n = 0; n <= spare; ++n)
                            if (used - n + misses <= room) {
                                wanted[at] = 1;
                                wanted.push_back(n);
                                break;
                            }
                    ends.push_back(wanted.size());
                }
    // The order of misses and of possible victims. A protected key must never occur in the result.
    const auto outside = [&](const Words& keys, const Words& keep) {
        in.push_back(5);
        for (const auto* list : {&keys, &keep}) {
            in.push_back(list->size());
            in.insert(in.end(), list->begin(), list->end());
        }
        const auto count = wanted.size();
        wanted.push_back(0);
        for (auto key : keys)
            if (std::find(keep.begin(), keep.end(), key) == keep.end()) {
                ++wanted[count];
                wanted.push_back(key);
            }
        ends.push_back(wanted.size());
    };
    outside({}, {});
    outside({}, {23});
    outside({23, 25}, {});
    outside({25, 23, 24, 23, 25}, {23, 23});
    outside({0, 383, 384, 15359, ~uint32_t(0)}, {0, 384, ~uint32_t(0)});
    outside({7, 9, 8}, {8, 7, 9});
    outside({5, 6, 7}, {19, 7, 5});
    // The three scale row encodings. W2 has 18 columns on four ranks and 36 on two.
    const auto row = [&](uint32_t mode, uint32_t columns, uint64_t room, uint64_t len) {
        in.insert(in.end(), {4, mode, columns}); put(in, room);
        put(wanted, len);
        ends.push_back(wanted.size());
    };
    row(0, 160, 161, 161);
    row(0, 160, 160, 0);
    row(1, 160, 22, 22);
    row(2, 160, 42, 42);
    row(1, 18, 5, 5);
    row(1, 18, 4, 0);
    row(2, 18, 7, 7);
    row(1, 36, 7, 7);
    row(2, 36, 11, 11);
    row(2, 36, 10, 0);
    row(3, 36, 100, 0);
    row(0, ~uint32_t(0), 1ull << 32, 1ull << 32);
    // Rank packs have 64 KiB blocks. Include the blocks of the first and last byte touched.
    const auto cover = [&](uint64_t start, uint32_t bytes, uint64_t end, uint64_t first, uint64_t len) {
        in.push_back(3); put(in, start); in.push_back(bytes); put(in, end);
        wanted.push_back(len != 0);
        if (len) { put(wanted, first); put(wanted, len); }
        ends.push_back(wanted.size());
    };
    const uint64_t block = 65536, high = ~uint64_t(0) - (block - 1);
    cover(0, 0, block, 0, 0);
    cover(0, 1, block - 1, 0, 0);
    cover(block, 1, block, 0, 0);
    cover(block - 1, 1, block, 0, block);
    cover(block - 1, 2, block, 0, 0);
    cover(block - 1, 2, 2 * block, 0, 2 * block);
    cover(block, block, 2 * block, block, block);
    cover(67072, 2949120, 8978432, block, 46 * block);
    cover(67072, 1474560, 4521984, block, 23 * block);
    cover(65535, ~uint32_t(0), 1ull << 33, 0, (1ull << 32) + block);
    cover(high - 1, 1, high, high - block, block);
    cover(high - 1, ~uint32_t(0), high, 0, 0);
    cover(~uint64_t(0), 1, high, 0, 0);
    for (size_t i = 0; i < count; ++i) {
        switch (below(3)) {
            case 0: split(in, wanted); break;
            case 1: {
                const uint32_t some = below(300), depth = below(4) ? 256 : below(300);
                in.insert(in.end(), {1, some, depth});
                wanted.push_back(pad_count_mod8(some, depth));
                break;
            }
            case 2: hear(in, wanted); break;
        }
        ends.push_back(wanted.size());
    }
    const std::string name = "/tmp/reads_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(wanted.size() + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = 0, start = 0;
    for (size_t i = 0; i < ends.size(); start = ends[i++])
        for (size_t at = start; at < ends[i]; ++at)
            if (at >= got.size() || got[at] != wanted[at]) {
                if (wrong++ < 5) std::printf("question %zu: word %zu is %u, and not %u\n", i, at - start, at < got.size() ? got[at] : 0, wanted[at]);
                break;
            }
    if (got.size() != wanted.size() || status) ++wrong;
    std::printf("%zu questions: %zu cuts with %zu pieces, %zu of them refused, and %zu batches, %zu of them good, with %zu bad answers; exit %d: %zu wrong\n",
                ends.size(), cuts, pieces_seen, refused, batches, good, bad_answers, status, wrong);
    return wrong != 0;
}
