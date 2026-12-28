// A toy model that needs all that a slot has, and what it gives one token at a time.
//
// It has the shape of the real one, and hashes instead of numbers. A row looks up something for its token and the three
// before it. Below layer 20 it depends on the last 2,541 of these: that is as far as 20 layers with windows of 128 rows
// reach. A row of a picture has what the image model makes of it instead of a token. At layers 2, 8, 14 and 20 it reads all compressed entries before it, and adds its own. Three of these four
// sources have an entry for two tokens, whose first half waits until the second one is there. Above layer 20 a row
// depends on what the last 2,541 rows brought there. The next token depends on the last row of all four ranks, each of
// which has other entries. So a wrong page, a missing copy, a window that isn't full again, or a rank that lost
// something changes the tokens from there on.
//
// `Alone` is the model without pages, slots or passes. It says what a request should get.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace play {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using List = std::vector<u32>;

constexpr int kRanks = 4, kSources = 4;
constexpr u32 kLayers = 40, kSourceLayer[kSources] = {2, 8, 14, 20};
constexpr u32 kPage = 64;                    // entries of a page
constexpr u32 kReach = 2541;                 // rows that a row depends on, with itself, in 20 layers
constexpr u32 kVocabulary = 129280, kLongest = 1u << 20;
constexpr u32 kNoToken = 2, kImage = 129264;  // what stands for a token before the first one, and for a row of an image
constexpr u32 kAbsent = ~0u;

inline u64 mix(u64 a, u64 b) {
    u64 x = (a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2))) * 0xff51afd7ed558ccdull;
    x = (x ^ (x >> 33)) * 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 29);
}

// Whether a source has an entry for two tokens.
constexpr bool halves(int source) { return source < 3; }

// How many whole entries a source has for so many tokens.
constexpr u32 entries_of(int source, u32 tokens) { return halves(source) ? tokens / 2 : tokens; }

// Sums over many entries are polynomials in an odd number, modulo 2^64. So each entry counts, and its place too, and
// the sum of a page can be used without looking at it again.
constexpr u64 kBase = 0x9fb21c651e98df25ull;
inline u64 power(u32 n) {
    static std::vector<u64> all{1};
    while (all.size() <= n) all.push_back(all.back() * kBase);
    return all[n];
}

// The last `kReach` rows, and their sum. Before the first row there are zeros.
class Window {
public:
    void push(u64 row) {
        u64 &oldest = rows_[at_];
        sum_ = sum_ * kBase + row - oldest * power(kReach);
        oldest = row;
        at_ = (at_ + 1) % kReach;
    }
    u64 sum() const { return sum_; }

private:
    std::vector<u64> rows_ = std::vector<u64>(kReach, 0);
    u64 sum_ = 0;
    u32 at_ = 0;
};

// How a request wants its tokens chosen, as three words. Without a temperature the seed doesn't matter.
using Sample = std::array<u32, 3>;
// Which tokens it lets come, as the bits of `top_p`, `top_k`, and the bits of `min_p`.
using Filter = std::array<u32, 3>;

// ---- What one rank computes for a row

// The token of a row, and the three before it, the nearest first.
using Four = std::array<u32, 4>;

inline u64 looked_up(int rank, u32 at, const Four &four) {
    return mix(mix(mix(rank + 1, at), (u64)four[0] << 32 | four[1]), (u64)four[2] << 32 | four[3]);
}
// A row of a picture looks nothing up. It gets what the image model makes of the picture for this very row. `picture` is
// a hash of its sides and its patches, and isn't 0.
inline u64 shown(int rank, u32 at, u64 picture, u32 row) { return mix(mix(mix(rank + 1, at), picture), row); }
// What a row is after it has read the entries of a source before it.
inline u64 reads(u64 row, int source, u64 sum) { return mix(mix(row, 100 + source), sum); }
// The first half of an entry for two tokens, from the row before it reads.
inline u64 first_half(u64 row, int source) { return mix(row, 200 + source); }
// An entry, from its first half or 0, and from the row after it has read.
inline u64 entry_from(u64 half, u64 row, int source) { return mix(mix(half, row), 300 + source); }
// The state after a row, from the window above layer 20.
inline u64 state_after(u64 high, u64 row) { return mix(high, row); }
// A rank's share of the token after a row. All ranks add theirs up.
inline u64 share_of(int rank, u64 state, u32 at, const Sample &sample) {
    u64 noise = 0;
    if (sample[2] << 1) for (u32 word : sample) noise = mix(noise + at, word);
    return mix(mix(state, rank), noise);
}
// One token in `image`, if that isn't 0, is that of an image's rows. A model can write it as any other.
inline u32 token_of(u64 sum, u32 words, u32 image = 0) {
    return image > 0 && sum / words % image == 0 ? kImage : sum % words;
}

// ---- Pictures

constexpr u32 kPatchSide = 14, kPatch = 3 * kPatchSide * kPatchSide;  // the numbers of a patch

// How many rows of a prompt a picture of so many patches has.
inline u32 picture_rows(u32 high, u32 wide) { return (high + 2) / 3 * ((wide + 2) / 3 + 1) + 2; }
// What is told apart of a picture. It isn't 0.
inline u64 picture_hash(u32 high, u32 wide, const List &patches) {
    u64 hash = mix(high, wide);
    for (u32 word : patches) hash = (hash ^ word) * 0xff51afd7ed558ccdull + (hash >> 31);
    return mix(hash, patches.size()) | 1;
}
struct Looked { u32 rows; u64 hash; };

// ---- One token at a time

class Alone {
public:
    Alone() {
        for (int rank = 0; rank < kRanks; ++rank) ranks_[rank].rank = rank;
    }
    u32 size() const { return text_.size(); }
    // The next token, or the next row of a picture.
    void add(u32 token, u64 picture = 0, u32 row = 0) {
        const u32 at = text_.size();
        text_.push_back(token);
        Four four{token, kNoToken, kNoToken, kNoToken};
        for (u32 back = 1; token != kImage && back < 4 && back <= at && text_[at - back] != kImage;
            ++back) four[back] = text_[at - back];
        for (Rank &one : ranks_) one.add(at, picture ? shown(one.rank, at, picture, row) : looked_up(one.rank, at, four));
    }
    // What all ranks together say about the next token.
    u64 sum(const Sample &sample) const {
        u64 sum = 0;
        for (const Rank &one : ranks_) sum += share_of(one.rank, one.state, text_.size() - 1, sample);
        return sum;
    }
    u32 next(const Sample &sample, u32 words, u32 image = 0) const { return token_of(sum(sample), words, image); }

private:
    struct Rank {
        int rank = 0;
        Window low, high;
        std::array<u64, kSources> sums{}, waits{};
        u64 state = 0;
        void add(u32 at, u64 begins) {
            low.push(begins);
            u64 row = low.sum();
            for (int source = 0; source < kSources; ++source) {
                const u64 before = row;
                row = reads(row, source, sums[source]);
                if (halves(source) && at % 2 == 0) { waits[source] = first_half(before, source); continue; }
                const u64 entry = entry_from(halves(source) ? waits[source] : 0, row, source);
                sums[source] += entry * power(halves(source) ? at / 2 : at);
            }
            high.push(row);
            state = state_after(high.sum(), row);
        }
    };
    std::array<Rank, kRanks> ranks_;
    List text_;
};

}  // namespace play
