// Compares `store` with `Store` of include/ds41_l20_ckpt.hpp on random slots, chunks and prompts: which chunks get a
// block and where it is, who writes which bytes of it, what each slot offers, and what a prompt reads.
//
//   bazel build //tests/store_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include tests/store_diff.cpp -o store_diff
//   ./store_diff 20000 1 bazel-bin/tests/store_run/store_run
//
// The C++ marks a slot as used when it looks something up. Here that is an operation of its own.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "ds41_l20_ckpt.hpp"

namespace l20 = ds41::l20_ckpt;

struct Op {
    uint32_t kind, a, b, c, d, e, f, g;
};

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "store_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    std::mt19937_64 random(std::strtoull(argv[2], nullptr, 10));
    auto below = [&](int64_t n) { return static_cast<int32_t>(random() % static_cast<uint64_t>(n)); };

    std::vector<Op> ops;
    std::vector<uint32_t> want;
    std::vector<size_t> asked; // Per word: its operation.
    auto put = [&](uint32_t v) {
        want.push_back(v);
        asked.push_back(ops.size() - 1);
    };
    auto put_wide = [&](uint64_t v) {
        put(uint32_t(v));
        put(uint32_t(v >> 32));
    };
    auto put_window = [&](const l20::Piece& p, int32_t c) {
        const int32_t i = p.index_of(c);
        put(uint32_t(c));
        put(uint32_t(p.owners[size_t(i)]));
        put_wide(p.window_off(i));
    };
    auto put_shares = [&](const l20::Piece& p, int32_t lo, int32_t hi) {
        for (int32_t half = 0; half < 2; ++half) {
            for (int32_t rank = 0; rank < ds41::kWorldSize; ++rank) {
                const l20::RowRange r = p.held(half, rank, lo, hi);
                put(uint32_t(r.rows()));
                if (r.rows() == 0) continue;
                const int32_t at = p.storage_row(half, rank, r.lo);
                put(uint32_t(r.lo));
                put_wide(p.h4_off(at));
                put_wide(p.pre_mix_off(at));
            }
        }
    };
    long begun = 0, refused = 0, published = 0, evictions = 0, offered = 0, read = 0, missing = 0, inherited = 0;

    for (long round = 0; round < rounds; ++round) {
        const int32_t slots = 1 + below(6), step = below(2) ? 2048 : 128 * (1 + below(20));
        const int32_t room = below(8) ? 1500 + below(20000) : below(2000);
        const int32_t base = below(8) ? 0 : 2147000000 / 128 * 128; // Where numbers are large.
        l20::Store store;
        store.init(slots, uint64_t(room) * 4096, step, 4);
        ops.push_back({0, uint32_t(slots), uint32_t(room), uint32_t(step), 0, 0, 0, 0});
        std::vector<int32_t> held(size_t(slots), 0), prompt(size_t(slots), 0);
        std::shared_ptr<l20::Piece> writing;
        int32_t writer = -1;
        auto touched = [&](int32_t slot) { // It is no longer writing.
            if (writer == slot) writing.reset(), writer = -1;
        };

        for (int turn = 10 + below(60); turn > 0; --turn) {
            const int32_t slot = below(slots);
            int32_t& has = held[size_t(slot)];
            int32_t& length = prompt[size_t(slot)];
            const int kind = below(12);
            if (kind < 6) {
                if (has >= length || below(20) == 0) {
                    if (below(3)) { // Another prompt, that may go on from what the slot has, or from another slot.
                        const int32_t donor = below(slots), hit = below(3) ? held[size_t(donor)] / 128 * 128 : below(held[size_t(donor)] + 1);
                        if (below(2) && donor != slot && hit > 0) {
                            ops.push_back({5, uint32_t(slot), uint32_t(donor), uint32_t(hit), 0, 0, 0, 0});
                            store.inherit(slot, 0, donor, 0, hit);
                            has = hit;
                            ++inherited;
                        } else {
                            const int32_t left = below(2) ? 0 : below(has + 1);
                            ops.push_back({4, uint32_t(slot), uint32_t(left), 0, 0, 0, 0, 0});
                            store.cut(slot, left);
                            has = left;
                        }
                    } else {
                        ops.push_back({3, uint32_t(slot), 0, 0, 0, 0, 0, 0});
                        store.drop(slot);
                        has = 0;
                    }
                    touched(slot);
                    if (has == 0 && base > 0) has = base;
                    length = has + 1 + (below(4) ? below(below(3) ? 6000 : 20000) : below(300));
                }
                // A chunk of it. It may also be one that starts earlier.
                const int32_t start = below(16) ? has : (has > base ? base + below(has - base + 1) : has);
                const int32_t rows = std::min(length - start, below(2) ? 8192 : 1 + below(9000));
                l20::ChunkShape shape;
                shape.start = start;
                shape.sharded = below(4) != 0;
                shape.a_rows = below(4) ? (rows + 1) / 2 : below(3) ? below(rows + 1) : below(2) ? rows : 0;
                shape.b_rows = rows - shape.a_rows;
                const int32_t valid = below(2) ? 0 : below(3) ? start : below(2) ? start + below(rows + 1) : below(start + 1);
                writing.reset();
                writer = -1;
                const uint64_t before = store.evictions();
                ops.push_back({1, uint32_t(slot), uint32_t(start), uint32_t(start + shape.a_rows), uint32_t(shape.end()),
                               uint32_t(shape.sharded), uint32_t(length), uint32_t(valid)});
                writing = store.begin(slot, shape, length, valid, [](int32_t) { return uint64_t(0); });
                evictions += long(store.evictions() - before);
                put(writing != nullptr);
                (writing ? begun : refused)++;
                has = shape.end();
                if (writing) {
                    writer = slot;
                    put(uint32_t(writing->off / 4096));
                    put(uint32_t((writing->bytes() + 4095) / 4096));
                    put(uint32_t(writing->range.lo));
                    put_shares(*writing, writing->range.lo, writing->range.hi);
                    put_wide(writing->boundaries.size());
                    for (const int32_t c : writing->boundaries) put_window(*writing, c);
                }
                if (below(10) == 0) continue;
            }
            if (kind < 6 || kind == 6) {
                ops.push_back({2, 0, 0, 0, 0, 0, 0, 0});
                if (writing) store.publish(writer, 0, std::move(writing)), ++published;
                writing.reset();
                writer = -1;
            } else if (kind == 7) {
                const int32_t left = below(4) ? below(has + 1) : has;
                ops.push_back({4, uint32_t(slot), uint32_t(left), 0, 0, 0, 0, 0});
                store.cut(slot, left);
                has = left;
                touched(slot);
            }
            const l20::Meta all = store.meta(slot, 0);
            ops.push_back({7, uint32_t(slot), 0, 0, 0, 0, 0, 0});
            put_wide(all.size());
            for (const l20::Boundary& b : all) {
                put(uint32_t(b.c));
                put(uint32_t(b.frontier_lo));
            }
            offered += long(all.size());
            if (kind >= 5 && (!all.empty() || below(4) == 0)) {
                const int32_t at = all.empty() || below(8) == 0 ? below(has + 1) : all[size_t(below(int64_t(all.size())))].c;
                const int32_t from = below(4) ? std::max(0, at - below(2600)) : below(2) ? at : below(at + 1);
                l20::PieceRef window;
                std::vector<l20::Store::Part> rows;
                ops.push_back({8, uint32_t(slot), uint32_t(at), uint32_t(from), 0, 0, 0, 0});
                const bool found = store.lookup(slot, 0, at, from, &window, &rows);
                put(found);
                (found ? read : missing)++;
                if (found) {
                    put_window(*window, at);
                    put_wide(rows.size());
                    std::reverse(rows.begin(), rows.end());
                    for (const auto& r : rows) {
                        put(uint32_t(r.piece->off / 4096));
                        put(uint32_t(r.lo));
                        put(uint32_t(r.hi));
                        put_shares(*r.piece, r.lo, r.hi);
                    }
                    ops.push_back({6, uint32_t(slot), 0, 0, 0, 0, 0, 0});
                }
            }
        }
    }

    const std::string stem = "store_diff." + std::string(argv[2]);
    std::ofstream(stem + ".in", std::ios::binary)
        .write(reinterpret_cast<const char*>(ops.data()), std::streamsize(ops.size() * sizeof(Op)));
    const std::string command = std::string(argv[3]) + " < " + stem + ".in > " + stem + ".out";
    if (std::system(command.c_str()) != 0) {
        std::fprintf(stderr, "the program failed\n");
        return 1;
    }
    std::vector<uint32_t> got(want.size() + 1);
    std::ifstream file(stem + ".out", std::ios::binary);
    file.read(reinterpret_cast<char*>(got.data()), std::streamsize(got.size() * 4));
    const size_t count = size_t(file.gcount()) / 4;
    for (size_t at = 0; at < std::min(count, want.size()); ++at) {
        if (got[at] != want[at]) {
            std::fprintf(stderr, "word %zu: %u, and the C++ has %u, after\n", at, got[at], want[at]);
            for (size_t n = asked[at] < 30 ? 0 : asked[at] - 30; n <= asked[at]; ++n) {
                const Op& o = ops[n];
                std::fprintf(stderr, "  %u: %u %u %u %u %u %u %u\n", o.kind, o.a, o.b, o.c, o.d, o.e, o.f, o.g);
            }
            return 1;
        }
    }
    if (count != want.size()) {
        std::fprintf(stderr, "%zu numbers, and not %zu\n", count, want.size());
        return 1;
    }
    std::printf("%zu operations and %zu numbers agree. %ld chunks got a block, %ld did not, and %ld were done. %ld slots lost "
                "theirs. %ld boundaries offered, %ld looked up and found, %ld not. %ld slots went on from another\n",
                ops.size(), want.size(), begun, refused, published, evictions, offered, read, missing, inherited);
    return 0;
}
