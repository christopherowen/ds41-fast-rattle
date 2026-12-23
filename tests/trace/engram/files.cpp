// Makes small tables of the Engram, and says what ds41-fast would give each rank of them. DS41 is its tree.
//   build.sh $DS41 OUT
//   files make FOLDER VERSION SEED     from FOLDER/fours: the hash's file, and each rank's part of both tables
//   files expect FOLDER SCRIPT         FOLDER/expect0 to 3: what `engram_rank` has to write for the script
//   files numbers FOLDER SCRIPT        the same for `engram_disk`, which has numbers in bf16 instead of bytes
//
// The tables have as many rows as the real ones, but only the pages with rows that `fours` finds are written. The rest
// is a hole in the file, so it takes no room. Each row's bytes come from its layer and its number, so a row that was
// read from another place shows.
//
// VERSION 1 has no header, and each rank has a quarter of the rows. In VERSION 2 each rank has six heads. The hash, the
// header and the place of a row in a file are the original's own functions. Its store needs CUDA, so three things are
// copied: who has which rows without a header (`src/engine/07_engram_store.cuh:292`), who gets which tokens (`:2355`),
// and that it reads a row of 264 bytes from its place.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include "ds41_config.h"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_prewarm.hpp"
// What the hash reads from its file is private.
#define class struct
#define private public
#include "ds41_engram_hash_exact.hpp"
#undef private
#undef class
#include "decoded.hpp"

using namespace ds41;
using namespace ds41::engram;

namespace {
[[noreturn]] void stop(const std::string& why) { fprintf(stderr, "files: %s\n", why.c_str()); exit(1); }

const uint64_t totals[2] = {uint64_t(kEngramTableSizeL1), uint64_t(kEngramTableSizeL14)};

// The constants of the released model, as `pack/export_engram_hash_1214.py` has them in `frozen_fixture`.
const uint64_t factors[2][4] = {{76632096046245, 4839876093313, 35959672319349, 73987337458391},
    {67716810739261, 51510806800915, 30921347202721, 82619226485591}};
const uint32_t primes[2][24] = {
    {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189, 16000207, 16000211,
        16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381, 16000393, 16000399, 16000403, 16000409,
        16000447, 16000463},
    {16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667, 16000669, 16000693,
        16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799, 16000813, 16000819, 16000841, 16000877,
        16000879, 16000889}};

void make_hash(const std::string& path, std::mt19937_64& rng) {
    auto m = std::make_unique<ExactHash::Metadata>();
    std::memcpy(m->magic, "DS41EGH1", 8);
    m->version = 1; m->vocab = kVocabSize; m->compressed_vocab = kEngramCompressedVocab;
    for (int li = 0; li < 2; ++li) {
        m->layers[li] = uint32_t(kEngramLayers[li]);
        uint32_t from = 0;
        for (int i = 0; i < 4; ++i) m->multipliers[li][i] = factors[li][i];
        for (int h = 0; h < 24; ++h) {
            m->primes[li][h] = primes[li][h];
            m->offsets[li][h] = from;
            from += primes[li][h];
        }
    }
    uint32_t next = 0;
    for (uint32_t t = 0; t < uint32_t(kVocabSize); ++t) {
        const uint32_t left = uint32_t(kVocabSize) - t, fresh = uint32_t(kEngramCompressedVocab) - next;
        m->token_map[t] = next == 0 || rng() % left < fresh ? next++ : uint32_t(rng() % next);
    }
    m->compressed_pad_id = m->token_map[kEngramPadTokenId];
    m->sha256 = engram_pw::detail::sha256_bytes(reinterpret_cast<const uint8_t*>(m.get()),
        offsetof(ExactHash::Metadata, sha256));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(m.get()), sizeof(*m));
}

void row_of(int li, uint64_t row, uint8_t* to) {
    uint64_t z = row * 2 + uint64_t(li);
    for (int i = 0; i < 33; ++i) {
        z += 0x9E3779B97F4A7C15ull;
        uint64_t mixed = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
        mixed ^= mixed >> 31;
        std::memcpy(to + 8 * i, &mixed, 8);
    }
}

std::string name(const std::string& folder, int li, uint32_t rank) {
    return folder + "/engram_L" + std::to_string(kEngramLayers[li]) + "_rank" + std::to_string(rank) + ".bin";
}

using Fours = std::vector<std::array<int64_t, 4>>;
Fours read_fours(const std::string& folder) {
    std::ifstream file(folder + "/fours", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    Fours fours(bytes.size() / 16);
    for (size_t i = 0; i < 4 * fours.size(); ++i) {
        uint32_t token;
        std::memcpy(&token, &bytes[4 * i], 4);
        fours[i / 4][i % 4] = token;
    }
    return fours;
}

ExactHash load(const std::string& folder) {
    ExactHash hash;
    std::string error;
    if (!hash.load(folder + "/" + ExactHash::kFilename, error)) stop(error);
    return hash;
}

// A table as the store sees it, for one rank.
struct Shard {
    bool header = false;
    BalancedShardHeaderV2 has{};
    uint64_t from = 0, end = 0, start = 0;
    int fd = -1;
    // `map_owned_packed4k_row`
    bool place(uint32_t head, uint64_t row, uint64_t& local) const {
        if (header) return balanced_shard_v2_map_row(has, head, row, local);
        if (row < from || row >= end) return false;
        local = row - from;
        return true;
    }
    uint64_t rows() const { return header ? has.local_rows : end - from; }
    uint64_t global(uint64_t local) const {
        if (!header) return from + local;
        for (int h = 0; h < 24; ++h)
            if (has.head_owner[h] == has.rank && local >= has.head_local_start[h]
                && local < has.head_local_start[h] + has.head_num_rows[h])
                return has.head_global_start[h] + (local - has.head_local_start[h]);
        stop("no head has this row");
    }
    void quarter(int li, uint32_t rank) {
        const uint64_t total = totals[li], part = (total + 4 - 1u) / 4;
        from = std::min(rank * part, total); end = std::min((rank + 1) * part, total);
    }
};

void make(const std::string& folder, int version, uint64_t seed) {
    std::mt19937_64 rng(seed);
    make_hash(folder + "/" + ExactHash::kFilename, rng);
    const ExactHash hash = load(folder);
    const Fours fours = read_fours(folder);
    for (int li = 0; li < 2; ++li) {
        std::vector<uint8_t> owners;
        for (int h = 0; h < 24; ++h) owners.push_back(uint8_t(h % 4));
        std::shuffle(owners.begin(), owners.end(), rng);
        for (uint32_t rank = 0; rank < 4; ++rank) {
            Shard shard;
            if (version == 2) {
                shard.header = true; shard.start = 4096;
                auto& h = shard.has;
                h.layer_id = uint32_t(kEngramLayers[li]); h.rank = rank; h.data_offset_bytes = 4096;
                uint64_t global = 0, local = 0;
                for (int i = 0; i < 24; ++i) {
                    h.head_owner[i] = owners[size_t(i)];
                    h.head_global_start[i] = global; h.head_num_rows[i] = primes[li][i];
                    h.head_local_start[i] = owners[size_t(i)] == rank ? local : kBalancedHeadNotOwned;
                    global += primes[li][i];
                    if (owners[size_t(i)] == rank) local += primes[li][i];
                }
                h.total_rows = global; h.local_rows = local;
            } else {
                shard.quarter(li, rank);
            }
            const std::string path = name(folder, li, rank);
            const int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
            const uint64_t size =
                shard.start + (shard.rows() + kRowsPerPackedPage - 1) / kRowsPerPackedPage * kPageBytes;
            if (fd < 0 || ftruncate(fd, off_t(size)) != 0) stop("can't make " + path);
            uint8_t page[4096];
            if (version == 2) {
                encode_balanced_shard_header_v2(shard.has, page);
                BalancedShardHeaderV2 again;
                if (!decode_balanced_shard_header_v2(page, again)
                    || !validate_balanced_shard_header_v2(again, uint32_t(kEngramLayers[li]), rank, 4, size))
                    stop("the original refuses the header");
                if (pwrite(fd, page, 4096, 0) != 4096) stop("can't write");
            }
            std::set<uint64_t> pages;
            uint64_t rows[24], local;
            for (const auto& four : fours) {
                if (!hash.row_ids(li, four.data(), rows)) stop("a token that isn't one");
                for (uint32_t h = 0; h < 24; ++h)
                    if (shard.place(h, rows[h], local)) pages.insert(local / kRowsPerPackedPage);
            }
            for (uint64_t each : pages) {
                std::memset(page, 0xAA, sizeof(page));
                for (uint64_t i = 0; i < kRowsPerPackedPage; ++i) {
                    const uint64_t row = each * kRowsPerPackedPage + i;
                    if (row < shard.rows()) row_of(li, shard.global(row), page + 264 * i);
                }
                if (pwrite(fd, page, 4096, off_t(shard.start + each * 4096)) != 4096) stop("can't write");
            }
            close(fd);
        }
    }
}

std::string in_bf16(const std::string& token) {
    std::string out(24 * 512, 0);
    for (int h = 0; h < 24; ++h)
        store::decoded(reinterpret_cast<const uint8_t*>(&token[264 * h]), reinterpret_cast<uint8_t*>(&out[512 * h]));
    return out;
}

void expect(const std::string& folder, const std::string& script, bool numbers) {
    const ExactHash hash = load(folder);
    const Fours fours = read_fours(folder);
    Shard shards[2][4];
    for (int li = 0; li < 2; ++li) for (uint32_t rank = 0; rank < 4; ++rank) {
        Shard& shard = shards[li][rank];
        uint8_t page[4096];
        struct stat about{};
        shard.fd = open(name(folder, li, rank).c_str(), O_RDONLY);
        if (shard.fd < 0 || fstat(shard.fd, &about) != 0 || pread(shard.fd, page, 4096, 0) != 4096) stop("no table");
        shard.header = std::memcmp(page, kBalancedShardMagicV2, 8) == 0;
        if (shard.header) {
            if (!decode_balanced_shard_header_v2(page, shard.has) || !validate_balanced_shard_header_v2(shard.has,
                uint32_t(kEngramLayers[li]), rank, 4, uint64_t(about.st_size))) stop("the original refuses the file");
            shard.start = shard.has.data_offset_bytes;
        } else {
            shard.quarter(li, rank);
        }
    }
    std::ofstream out[4];
    for (int rank = 0; rank < 4; ++rank)
        out[rank].open(folder + "/expect" + std::to_string(rank), std::ios::binary | std::ios::trunc);
    std::ifstream lines(script);
    std::string line, what;
    // The prompt's pass that runs, if there is one.
    size_t start = 0, count = 0, first = 0;
    bool shared = false;
    for (uint32_t number = 0; std::getline(lines, line); ++number) {
        std::istringstream words(line);
        words >> what;
        if (what == "begin") {
            words >> start >> count >> first >> shared;
        } else if (what == "end") {
            count = 0;
        } else if (what == "fetch") {
            size_t layer, from, rows;
            words >> layer >> from >> rows;
            const int li = layer == size_t(kEngramLayers[0]) ? 0 : 1;
            // A decode pass between a prompt's layers may be about tokens that the prompt has too. It has no more than
            // 192 of them, and no block of a prompt that is shared out has so few.
            const bool prompt = count > 0 && shared && rows > 192;
            if (prompt && (from < start || from + rows > start + count)) stop("a block outside of the prompt");
            uint32_t begins[4] = {0, 0, 0, 0}, have[4] = {0, 0, 0, 0};
            std::string bytes[4];
            for (size_t i = 0; i < rows; ++i) {
                uint64_t ids[24], local;
                if (!hash.row_ids(li, fours[from + i].data(), ids)) stop("a token that isn't one");
                std::string token(24 * 264, 0);
                for (uint32_t h = 0; h < 24; ++h) {
                    int owners = 0;
                    for (const Shard& shard : shards[li]) {
                        if (!shard.place(h, ids[h], local)) continue;
                        ++owners;
                        const off_t at = off_t(shard.start + packed_row_file_offset(local));
                        if (pread(shard.fd, &token[264 * h], 264, at) != 264) stop("a row outside of the file");
                    }
                    if (owners != 1) stop("a row with " + std::to_string(owners) + " owners");
                }
                // `:2355` to `:2378`
                const uint32_t M = uint32_t(count), ma = first ? uint32_t(first) : 0;
                const uint32_t tok_m = uint32_t(from + i - start);
                const uint32_t stride = (M + 3) / 4, ma_stride = ma / 4, mb_stride = (M - ma + 3) / 4;
                const uint32_t q = !prompt ? 0 : !ma ? tok_m / stride : tok_m < ma ? tok_m / ma_stride
                    : (tok_m - ma) / mb_stride;
                for (uint32_t rank = 0; rank < 4; ++rank) {
                    if (prompt && rank != q) continue;
                    if (have[rank]++ == 0) begins[rank] = uint32_t(i);
                    bytes[rank] += numbers ? in_bf16(token) : token;
                }
            }
            for (int rank = 0; rank < 4; ++rank) {
                const uint32_t head[3] = {number, begins[rank], have[rank]};
                out[rank].write(reinterpret_cast<const char*>(head), 12);
                out[rank].write(bytes[rank].data(), std::streamsize(bytes[rank].size()));
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "make") make(argv[2], atoi(argv[3]), std::stoull(argv[4]));
    else if (argc == 4 && std::string(argv[1]) == "expect") expect(argv[2], argv[3], false);
    else if (argc == 4 && std::string(argv[1]) == "numbers") expect(argv[2], argv[3], true);
    else stop("files make FOLDER VERSION SEED, or files expect or numbers FOLDER SCRIPT");
}
