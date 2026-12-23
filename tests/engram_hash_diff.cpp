// The original half of tests/engram_hash_diff.rs. Emit the digest, then one four and its 48 global rows per line.
#include "ds41_engram_hash_exact.hpp"

#include <iostream>
#include <random>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    ds41::engram::ExactHash hash;
    std::string error;
    if (!hash.load(argv[1], error) || !hash.exact()) return 1;
    std::cout << hash.digest_u64() << '\n';
    std::mt19937 rng(1214);
    for (int token = 0; token < ds41::kVocabSize; ++token) {
        int64_t four[4] = {token, 2, 2, 2};
        for (int i = 1; i < 4; ++i) {
            if (token % 4 == 1) four[i] = token;
            if (token % 4 >= 2) four[i] = rng() % ds41::kVocabSize;
        }
        for (auto t : four) std::cout << t << ' ';
        for (int layer : {0, 1}) {
            uint64_t rows[24];
            if (!hash.row_ids(layer, four, rows)) return 1;
            for (auto row : rows) std::cout << row << ' ';
        }
        std::cout << '\n';
    }
}
