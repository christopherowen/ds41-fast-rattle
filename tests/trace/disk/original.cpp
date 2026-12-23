// ds41-fast's readers and its file for parked conversations, doing what a script says: `original FOLDER SEED SCRIPT`.
//
// `src/bin/disk_run.rs` of `mover-disk` does the same with the port. FOLDER has the file `table`, which `original
// FOLDER` alone makes. Every byte of it can be computed, and so can every block. After each line both say whether it
// went well, and stop if what they got is wrong.
//
//   read N WHERE       N reads at once, into the buffer that the kernel knows (0) or into another one (1)
//   pipe N WHERE       the same, but something else goes on once the kernel has them
//   odd WHAT           a read that has to be refused: 0 an odd length, 1 an odd place in the file, 2 a place outside of
//   the buffer
//   put BLOCK PIECE    writes a block, PIECE bytes at a time
//   get BLOCK N        reads N blocks in a row and checks their sums. They have what `put` wrote, or nothing for
//   `erase`
//   erase BLOCK        writes zeros over a block
//   sync
#include "ds41_engram_uring.hpp"
#include "ds41_nvme_kv_store.hpp"
#include "ds41_nvme_kv_tier.hpp"

#include <fstream>
#include <memory>
#include <random>
#include <sstream>

using namespace ds41;

namespace {

constexpr uint64_t kPages = 16384;   // of the table
constexpr size_t kRoom = 16u << 20, kOther = 4u << 20;
uint64_t g_seed = 0;

uint64_t mix(uint64_t line, uint64_t at) {
    uint64_t z = g_seed * 0x9E3779B97F4A7C15ull + line * 0xD1B54A32D192ED03ull + at * 0xA0761D6478BD642Full;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
// The table is the same for all seeds.
uint64_t word_of_table(uint64_t at) {
    const uint64_t z = (at + 1) * 0x9E3779B97F4A7C15ull; return (z ^ (z >> 29)) * 0xBF58476D1CE4E5B9ull;
}
uint64_t word_of_block(uint64_t block, uint64_t at) { return word_of_table((block + 1) << 40 | at); }

[[noreturn]] void stop(const char* what, int code) { printf("stops: %s\n", what); fflush(stdout); _exit(code); }
void say(const std::string& text) { (void)!write(-77, text.data(), text.size()); }

struct Reads { std::vector<engram::ReadRequest> all; std::vector<std::pair<uint64_t, uint32_t>> from; };

// Reads of 1 to 64 pages into places that don't touch each other.
Reads some_reads(uint64_t line, uint64_t count, uint8_t* buffer, size_t room) {
    Reads reads;
    uint64_t to = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t kind = mix(line, 3 * i),
            pages = kind % 8 == 0 ? 1 + (kind >> 8) % 64 : kind % 8 == 1 ? 0 : 1 + (kind >> 8) % 3;
        to += 4096 * (mix(line, 3 * i + 1) % 2);
        if (to + 4096 * pages > room) break;
        const uint64_t from = 4096 * (mix(line, 3 * i + 2) % (kPages - 64));
        reads.all.push_back({from, buffer + to, uint32_t(4096 * pages)});
        to += 4096 * pages;
    }
    return reads;
}
void check_reads(const Reads& reads) {
    for (const engram::ReadRequest& read : reads.all)
        for (uint64_t i = 0; i < read.byte_len / 8; ++i)
            if (static_cast<const uint64_t*>(read.dst_buf)[i] != word_of_table(read.file_offset / 8 + i))
                stop("wrong bytes", 5);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string folder = argc > 1 ? argv[1] : ".";
    if (argc == 2) {
        std::vector<uint64_t> words(kPages * 512);
        for (uint64_t i = 0; i < words.size(); ++i) words[i] = word_of_table(i);
        std::ofstream file(folder + "/table", std::ios::binary);
        file.write(reinterpret_cast<const char*>(words.data()), long(words.size() * 8));
        return file.good() ? 0 : 2;
    }
    if (argc != 4) return 2;
    g_seed = strtoull(argv[2], nullptr, 10);
    std::ifstream script(argv[3]);

    auto reader = std::make_unique<engram::RawUringEngramReader>();
    engram::ReaderOptions options;
    options.ring_depth = 512; options.slab_bytes = kRoom; options.cqe_wait_timeout_ms = 15000;
    // The port always refuses what isn't aligned. The original does so by itself only if the file is read around the
    // cache.
    options.enforce_o_direct_alignment = true;
    if (!reader->open(folder + "/table", options)) stop("no table", 3);
    engram::SlabLease lease = reader->acquire_slab_lease();
    uint8_t* room = static_cast<uint8_t*>(lease.data());
    void* memory = nullptr;
    if (posix_memalign(&memory, 4096, kOther) != 0) return 2;
    uint8_t* other = static_cast<uint8_t*>(memory);
    memset(other, 0, kOther);
    printf("reader: quick %d, direct %d, fills %d\n", reader->using_io_uring(), reader->is_o_direct(),
        reader->pad_mod8_active());
    char text[100];
    snprintf(text, sizeof text, "name room %lu %zu", uint64_t(room), kRoom); say(text);
    snprintf(text, sizeof text, "name other %lu %zu", uint64_t(other), kOther); say(text);

    auto store = std::make_shared<nvme_kv::Store>();
    nvme_kv::StoreConfig config;
    config.dir = folder + "/kv"; config.rank = 0; config.file_bytes = 41u << 20; config.min_free_bytes = 1u << 20;
    std::string why;
    if (!store->open(config, nvme_kv::Digest{}, &why)) stop(why.c_str(), 3);
    void* blocks = nullptr;
    if (posix_memalign(&blocks, 4096, nvme_kv::Reader::kStagingBytes) != 0) return 2;
    uint8_t* staging = static_cast<uint8_t*>(blocks);
    auto block_reader = std::make_unique<nvme_kv::Reader>();
    block_reader->start(store, staging, 4);
    snprintf(text, sizeof text, "name staging %lu %zu", uint64_t(staging), nvme_kv::Reader::kStagingBytes); say(text);
    std::map<uint32_t, nvme_kv::BlockCrc> sums;
    say("begin");

    uint64_t line = 0;
    std::string words;
    while (std::getline(script, words)) {
        std::istringstream in(words);
        std::string what; uint64_t a = 0, b = 0;
        in >> what >> a >> b;
        ++line;
        say("line " + std::to_string(line));
        bool well = true;
        if (what == "read" || what == "pipe") {
            const Reads reads = some_reads(line, a, b ? other : room, b ? kOther : kRoom);
            bool told = false;
            const auto tell = [](void* flag) { *static_cast<bool*>(flag) = true; };
            well = reader->read_batch(reads.all.data(), uint32_t(reads.all.size()), engram::ReadMode::Auto,
                what == "pipe" ? +tell : nullptr, &told);
            if (well) check_reads(reads);
        } else if (what == "odd") {
            const engram::ReadRequest reads[] = {{0, room, 100}, {512, room, 4096}, {0, room + kRoom - 4096, 8192}};
            well = reader->read_batch(&reads[a % 3], 1);
        } else if (what == "put") {
            std::vector<uint64_t> bytes(nvme_kv::kBlockBytes / 8 + 512);
            uint8_t* start = reinterpret_cast<uint8_t*>((uintptr_t(bytes.data()) + 4095) / 4096 * 4096);
            for (uint64_t i = 0; i < nvme_kv::kBlockBytes / 8; ++i)
                reinterpret_cast<uint64_t*>(start)[i] = word_of_block(a, i);
            sums[uint32_t(a)] = nvme_kv::block_crc(start);
            for (size_t done = 0; done < nvme_kv::kBlockBytes && well; done += b)
                well = store->write_piece(uint32_t(a), done, start + done,
                std::min<size_t>(b, nvme_kv::kBlockBytes - done));
        } else if (what == "erase") {
            std::vector<uint8_t> nothing(nvme_kv::kBlockBytes + 4096);
            const uint8_t* start = reinterpret_cast<const uint8_t*>((uintptr_t(nothing.data()) + 4095) / 4096 * 4096);
            sums[uint32_t(a)] = nvme_kv::block_crc(start);
            well = store->write_piece(uint32_t(a), 0, start, nvme_kv::kBlockBytes);
        } else if (what == "get") {
            nvme_kv::Record record;
            for (uint32_t i = 0; i < b; ++i) {
                record.blocks.push_back(uint32_t(a) + i); record.crc.push_back(sums[uint32_t(a) + i]);
            }
            record.m.n_blocks = uint32_t(b); record.m.payload_bytes = b * nvme_kv::kBlockBytes;
            well = block_reader->read(record, nvme_kv::Clock::now() + std::chrono::seconds(20),
                [&](int, uint64_t off, size_t n, const uint8_t* p) {
                    for (size_t i = 0; i < n / 8; ++i) {
                        const uint32_t block = uint32_t(a + (off + 8 * i) / nvme_kv::kBlockBytes);
                        const uint64_t got = reinterpret_cast<const uint64_t*>(p)[i];
                        if (got != word_of_block(block, (off / 8 + i) % (nvme_kv::kBlockBytes / 8)) && got != 0)
                            stop("a wrong block", 5);
                    }
                    return true;
                }, [](int) { return true; }, &why);
        } else if (what == "sync") well = store->sync();
        else return 2;
        printf("line %lu: %s", line, well ? "well" : "refused");
        if (what == "put") for (const uint32_t sum : sums[uint32_t(a)]) printf(" %08x", sum);
        printf("\n");
    }
    say("end");
    const engram::ReaderStats stats = reader->stats();
    printf("batches %lu, bytes %lu\n", stats.batches_completed, stats.bytes_read);
    block_reader.reset(); store->close(); lease = {}; reader.reset();
    free(blocks);
    // The reader doesn't say whether the disk may still write into `other`, so this can't free it.
    say("over");
    printf("all as computed\n");
    return 0;
}
