// Compares `shelf` and `label` with include/ds41_nvme_kv_store.hpp and the writer of include/ds41_nvme_kv_tier.hpp, and
// lets the power fail.
//
//   bazel build //tests/shelf_run
//   g++ -std=c++17 -O2 -pthread -I<ds41-fast>/include tests/shelf_diff.cpp -o shelf_diff
//   ./shelf_diff 200 1 bazel-bin/tests/shelf_run/shelf_run
//   KEEP=<folder> ./shelf_diff ...     # leaves our last file there, for scripts/nvme_kv_ctl.py
//
// The first half of the rounds makes the same calls to both. Then both do all that is left to do, and the C++'s file
// has to be the same as ours, byte by byte. Ours is only in memory here. Sometimes both start again, also with a
// damaged file.
//
// In the second half our disk fails. A step may not work, and the power may fail at any time. Then each sector has what
// was synced last, or anything that was written to it after that. Each record that is found has to have all of its
// data, each block that isn't zero has to have its bit, and what was stored has to be there still.
//
// The C++ differs on purpose where the space is held by records that are being written: it gives up all others and
// refuses then, and `shelf` refuses at once. It also takes a second record with the uid of one that is being written.
// Such calls are only made to `shelf`, and counted.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ds41_nvme_kv_tier.hpp"

namespace kv = ds41::nvme_kv;
using Bytes = std::vector<uint8_t>;
constexpr size_t kMiB = kv::kBlockBytes, kSector = kv::kSectorBytes;

[[noreturn]] static void fail(const std::string& what) {
    std::printf("DIFFERS: %s\n", what.c_str());
    std::exit(1);
}

// The program, which answers one question at a time.
struct Program {
    int in = -1, out = -1;
    pid_t pid = -1;
    Bytes question;
    std::vector<uint64_t> numbers;
    Bytes bytes;

    explicit Program(const char* path) {
        int to[2], from[2];
        if (::pipe(to) || ::pipe(from)) fail("pipe");
        pid = ::fork();
        if (pid == 0) {
            ::dup2(to[0], 0);
            ::dup2(from[1], 1);
            for (int fd : {to[0], to[1], from[0], from[1]}) ::close(fd);
            ::execl(path, path, static_cast<char*>(nullptr));
            ::_exit(127);
        }
        ::close(to[0]);
        ::close(from[1]);
        in = to[1];
        out = from[0];
    }
    ~Program() {
        ::close(in);
        ::close(out);
        ::waitpid(pid, nullptr, 0);
    }
    Program& put(uint64_t v) {
        const size_t at = question.size();
        question.resize(at + 8);
        std::memcpy(question.data() + at, &v, 8);
        return *this;
    }
    Program& put(const uint8_t* p, size_t n) {
        put(n);
        question.insert(question.end(), p, p + n);
        return *this;
    }
    void read(void* p, size_t n) {
        auto* to = static_cast<uint8_t*>(p);
        while (n) {
            const ssize_t got = ::read(out, to, n);
            if (got <= 0) fail("the program ended");
            to += got;
            n -= static_cast<size_t>(got);
        }
    }
    void ask() {
        for (size_t at = 0; at < question.size();) {
            const ssize_t n = ::write(in, question.data() + at, question.size() - at);
            if (n <= 0) fail("the program doesn't listen");
            at += static_cast<size_t>(n);
        }
        question.clear();
        uint64_t n = 0;
        read(&n, 8);
        numbers.resize(n);
        read(numbers.data(), 8 * n);
        read(&n, 8);
        bytes.resize(n);
        read(bytes.data(), n);
    }
};

// Our file. Each sector remembers what was written to it since the last sync that worked.
struct Disk {
    Bytes now;  // what a read gives while the power is on
    Bytes safe; // what is there for sure
    std::map<size_t, std::vector<std::vector<uint8_t>>> open;

    void write(size_t at, const uint8_t* p, size_t n) {
        for (size_t done = 0; done < n; done += kSector) {
            std::vector<uint8_t> sector(p + done, p + done + kSector);
            std::memcpy(now.data() + at + done, sector.data(), kSector);
            open[at + done].push_back(std::move(sector));
        }
    }
    void sync() {
        for (auto& [at, all] : open) std::memcpy(safe.data() + at, all.back().data(), kSector);
        open.clear();
    }
    // Each sector gets one of its states, for good.
    template <class Random> void settle(Random& random, bool whole) {
        for (auto& [at, all] : open) {
            const size_t pick = whole ? all.size() : random() % (all.size() + 1);
            if (pick > 0) std::memcpy(safe.data() + at, all[pick - 1].data(), kSector);
        }
        open.clear();
    }
};

static void fill(uint64_t uid, uint64_t off, size_t n, uint8_t* p) {
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t w = (uid * 0x9E3779B97F4A7C15ull) ^ ((off + i) * 0xD6E8FEB86659FD93ull) ^ 1u;
        std::memcpy(p + i, &w, std::min<size_t>(8, n - i));
    }
}

static void block_of(uint64_t uid, uint64_t payload, uint32_t index, uint8_t* p) {
    const uint64_t off = uint64_t(index) * kMiB;
    const size_t n = size_t(std::min<uint64_t>(kMiB, payload - off));
    fill(uid, off, n, p);
    std::memset(p + n, 0, kMiB - n);
}

struct Job {
    kv::SpillJob theirs;
    uint64_t uid;
    uint32_t slot;
    uint32_t need;
};

struct Round {
    Program& program;
    std::mt19937_64 random;
    uint32_t blocks = 0;
    uint64_t now = 1000000, next_uid = 1;
    int64_t ttl = 0;
    Disk disk;
    std::map<uint64_t, uint64_t> payload; // of each uid ever used
    std::vector<uint32_t> slots;          // of the jobs
    uint8_t* block = static_cast<uint8_t*>(std::aligned_alloc(4096, kMiB));
    long calls = 0, steps = 0, stored = 0, on_purpose = 0, evictions = 0, starts = 0, failures = 0, broken = 0;

    explicit Round(Program& p) : program(p) {}
    uint64_t below(uint64_t n) { return random() % n; }
    size_t bytes() const { return kv::kDataOffset + size_t(blocks) * kMiB; }

    void start(bool bits_fail = false) {
        ++starts;
        program.put(0).put(blocks).put(uint64_t(ttl));
        const size_t n = (blocks / 8u + kSector) / kSector * kSector;
        program.put(disk.now.data() + kv::kBitmapOffset, bits_fail ? 0 : n);
        program.put(disk.now.data() + kv::kUsageOffset, 4 * kSector);
        std::vector<uint32_t> some;
        for (uint32_t e = 0; e < kv::kMaxRecords; ++e) {
            const uint8_t* p = disk.now.data() + kv::Store::entry_offset(e);
            if (std::any_of(p, p + 8, [](uint8_t b) { return b != 0; })) some.push_back(e);
        }
        program.put(some.size());
        for (uint32_t e : some) {
            program.put(e).put(1).put(disk.now.data() + kv::Store::entry_offset(e), kv::kEntryBytes);
        }
        program.ask();
        if (program.bytes.size() != 2 * kSector) fail("the superblock's size");
        disk.write(0, program.bytes.data(), kSector);
        disk.write(kv::kTtlOffset, program.bytes.data() + kSector, kSector);
        disk.sync();
        slots.clear();
    }

    std::vector<uint64_t> live() {
        program.put(7).put(now).ask();
        return program.numbers;
    }
    std::vector<uint64_t> described(uint64_t uid) {
        program.put(8).put(uid).ask();
        return program.numbers;
    }

    // One step. False if there is none.
    bool step(int odds) {
        program.put(10).ask();
        const std::vector<uint64_t> what = program.numbers;
        const Bytes data = program.bytes;
        if (what[0] == 0) return false;
        ++steps;
        bool works = odds == 0 || below(uint64_t(odds)) != 0;
        failures += !works;
        kv::BlockCrc sum{};
        auto write = [&](size_t at, const uint8_t* p, size_t n) {
            if (works) return disk.write(at, p, n);
            for (size_t done = 0; done < n; done += kSector) if (below(2)) disk.write(at + done, p + done, kSector);
        };
        static const Bytes zeros(kMiB, 0);
        switch (what[0]) {
        case 1: write(kv::Store::entry_offset(uint32_t(what[1])), zeros.data(), kSector); break;
        case 2: write(kv::kBitmapOffset, data.data(), data.size()); break;
        case 3:
            if (works) disk.sync(); else disk.settle(random, false);
            break;
        case 4: {
            uint64_t uid = 0;
            for (const auto& [seq, one] : numbered) if (seq == what[1]) uid = one;
            if (uid == 0) fail("data of a record that nobody asked for");
            block_of(uid, payload[uid], uint32_t(what[3]), block);
            sum = kv::block_crc(block);
            write(kv::kDataOffset + size_t(what[4]) * kMiB, block, kMiB);
            break;
        }
        case 5:
            if (data.size() != kv::kEntryBytes) fail("an entry's size");
            write(kv::Store::entry_offset(uint32_t(what[1])), data.data(), data.size());
            break;
        case 6: write(kv::kDataOffset + size_t(what[1]) * kMiB, zeros.data(), kMiB); break;
        case 7: write(kv::kUsageOffset, data.data(), data.size()); break;
        default: fail("a step that nobody knows");
        }
        program.put(11).put(works).put(sum[0]).put(sum[1]).put(sum[2]).put(sum[3]).ask();
        return true;
    }

    std::vector<std::pair<uint64_t, uint64_t>> numbered; // seq and uid of what was reserved since the start
    uint64_t seq = 0;                                    // the last number given out, known from the records

    kv::RecordMeta meta() {
        kv::RecordMeta m;
        m.uid = next_uid++;
        m.token_digest = random();
        m.namespace_id = random();
        m.created_unix = int64_t(now);
        m.payload_bytes = below(12) == 0 ? below(2) * (blocks + 1) * kMiB : 1 + below(below(3) ? 3 * kMiB : 7 * kMiB);
        m.ckpt_hash = random();
        m.len = int32_t(1 + below(1u << 20));
        m.ckpt_len = int32_t(below(uint64_t(m.len)));
        m.strict_end = 5;
        m.strict_chunk = 6;
        m.strict_frozen = 7;
        m.relaxed_end = 8;
        const kv::SnapMeta snap{43, 3, {11, 12, 13, 14}, {-1, 16, 17}, 5, -1, 9};
        m.snap = snap;
        return m;
    }
    bool reserve(const kv::RecordMeta& m, uint32_t slot, const std::vector<uint64_t>& replaces) {
        payload[m.uid] = m.payload_bytes;
        program.put(1).put(m.uid).put(m.token_digest).put(m.namespace_id);
        program.put(uint64_t(m.created_unix)).put(m.payload_bytes);
        program.put(m.ckpt_hash).put(uint64_t(m.len)).put(uint64_t(m.ckpt_len)).put(slot).put(replaces.size());
        for (uint64_t uid : replaces) program.put(uid);
        program.ask();
        return program.numbers.at(0) == 1;
    }
};

// ---- The same calls to both ----

struct Theirs {
    std::shared_ptr<kv::Store> store = std::make_shared<kv::Store>();
    std::unique_ptr<kv::Writer> writer;
    kv::StoreConfig cfg;
    kv::Digest identity;
    uint8_t* staging = static_cast<uint8_t*>(std::aligned_alloc(4096, kMiB));

    void open(bool want_fresh) {
        std::string err, fresh;
        store = std::make_shared<kv::Store>();
        if (!store->open(cfg, identity, &err, &fresh)) fail("the C++ can't open its file: " + err);
        if (want_fresh != !fresh.empty()) fail("the C++ made a new file: " + fresh);
        writer = std::make_unique<kv::Writer>();
        writer->start(store, kv::TierConfig{}, staging);
    }
    void close() {
        writer->stop();
        writer.reset();
        store->close();
    }
};

static Bytes read_file(const std::string& path, size_t n) {
    Bytes all(n);
    const int fd = ::open(path.c_str(), O_RDONLY);
    size_t at = 0;
    while (at < n) {
        const ssize_t got = ::pread(fd, all.data() + at, n - at, off_t(at));
        if (got <= 0) fail("read " + path);
        at += size_t(got);
    }
    ::close(fd);
    return all;
}

static void write_file(const std::string& path, size_t at, const uint8_t* p, size_t n) {
    const int fd = ::open(path.c_str(), O_WRONLY);
    if (::pwrite(fd, p, n, off_t(at)) != ssize_t(n)) fail("write " + path);
    ::close(fd);
}

static void compare(Round& r, Theirs& t, const char* when) {
    const Bytes file = read_file(t.store->path(), r.bytes());
    if (file != r.disk.now) {
        size_t at = 0;
        while (file[at] == r.disk.now[at]) ++at;
        size_t many = 0;
        for (size_t i = 0; i < file.size(); ++i) many += file[i] != r.disk.now[i];
        fail(std::string(when) + ": " + std::to_string(many) + " bytes of the file, the first at " +
             std::to_string(at) + ": " +
             std::to_string(r.disk.now[at]) + " and not " + std::to_string(file[at]));
    }
    std::vector<std::pair<uint64_t, uint64_t>> order, order2;
    std::vector<uint64_t> uids = t.store->uids();
    const std::vector<uint64_t> live = r.live();
    if (live.size() != 2 * uids.size()) fail(std::string(when) + ": how many records there are");
    for (uint64_t uid : uids) {
        kv::Record rec;
        t.store->find(uid, &rec);
        const std::vector<uint64_t> d = r.described(uid);
        if (d.empty()) fail(std::string(when) + ": a record is missing");
        if (d[0] != rec.entry || d[1] != uint64_t(rec.last_used) || d[3] != rec.m.seq) {
            fail(std::string(when) + ": entry, last use or number");
        }
        const std::vector<uint64_t> blocks(rec.blocks.begin(), rec.blocks.end());
        if (blocks != std::vector<uint64_t>(d.begin() + 4, d.end())) {
            fail(std::string(when) + ": blocks");
        }
        order.push_back({d[2], uid});
        order2.push_back({rec.lru, uid});
    }
    std::sort(order.begin(), order.end());
    std::sort(order2.begin(), order2.end());
    for (size_t i = 0; i < order.size(); ++i) {
        if (order[i].second != order2[i].second) fail(std::string(when) + ": which was used last");
    }
}

static void both(Round& r, uint64_t seed, const std::string& dir) {
    r.random.seed(seed);
    r.blocks = uint32_t(8 + r.below(17));
    r.ttl = r.below(3) ? int64_t(20 + r.below(60)) : 0;
    r.disk = Disk{Bytes(r.bytes(), 0), Bytes(r.bytes(), 0), {}};
    r.numbered.clear();
    r.payload.clear();
    Theirs t;
    t.cfg.dir = dir;
    t.cfg.file_bytes = r.bytes();
    t.cfg.min_free_bytes = 0;
    t.cfg.ttl_s = r.ttl;
    t.identity.fill(1);
    (void)::unlink(kv::Store::file_path(dir, 0).c_str());
    t.open(true);
    r.start();
    std::vector<uint64_t> known;
    for (int turn = 0; turn < 25; ++turn) {
        std::vector<Job> jobs;
        auto some = [&]() -> uint64_t {
            return known.empty() || r.below(8) == 0 ? 1 + r.below(r.next_uid + 1) : known[r.below(known.size())];
        };
        for (uint64_t more = r.below(7); more > 0; --more) {
            ++r.calls;
            r.now += r.below(12);
            switch (r.below(9)) {
            case 0: case 1: case 2: case 3: {
                kv::RecordMeta m = r.meta();
                if (r.below(12) == 0) m.uid = r.below(2) ? 0 : some();
                const uint32_t slot = uint32_t(r.below(4));
                std::vector<uint64_t> replaces;
                while (r.below(3) == 0) replaces.push_back(some());
                const uint64_t old = r.payload.count(m.uid) ? r.payload[m.uid] : 0;
                const bool fits = r.reserve(m, slot, replaces);
                uint64_t held = 0;
                bool twice = false;
                for (const Job& j : jobs) { held += j.need; twice |= j.uid == m.uid; }
                const uint64_t need = (m.payload_bytes + kMiB - 1) / kMiB;
                if (!fits) r.payload[m.uid] = old;
                if (!fits && (twice || (need <= r.blocks && r.blocks - held < need))) { ++r.on_purpose; break; }
                Job j;
                const size_t before = t.store->count();
                if (t.store->reserve(m, &j.theirs.rec) != fits) fail("whether a record fits");
                if (!fits) break;
                r.evictions += long(before - t.store->count());
                j.uid = m.uid;
                j.slot = slot;
                j.need = uint32_t(need);
                j.theirs.slot = int32_t(slot);
                j.theirs.supersede = replaces;
                j.theirs.read = [uid = m.uid](uint64_t off, size_t n, uint8_t* dst) {
                    fill(uid, off, n, dst);
                    return true;
                };
                r.numbered.push_back({j.theirs.rec.m.seq, m.uid});
                jobs.push_back(std::move(j));
                ++r.stored;
                break;
            }
            case 4: {
                const uint64_t slot = r.below(6) == 0 ? 64 : r.below(4);
                r.program.put(2).put(slot).ask();
                if (r.program.numbers.at(0) != 0) fail("a job that isn't written has to be waited for");
                for (size_t i = 0; i < jobs.size();) {
                    if (slot == 64 || jobs[i].slot == slot) {
                        t.store->release(jobs[i].theirs.rec);
                        jobs.erase(jobs.begin() + long(i));
                    } else ++i;
                }
                break;
            }
            case 5: {
                const uint64_t uid = some();
                (void)t.store->drop(uid);
                r.program.put(3).put(uid).ask();
                break;
            }
            case 6: {
                const uint64_t uid = some(), when = r.now + (r.below(5) ? 0 : r.below(100));
                t.store->touch(uid, int64_t(when));
                r.program.put(4).put(uid).put(when).ask();
                break;
            }
            case 7: {
                std::vector<uint64_t> gone = t.store->expire(int64_t(r.now));
                r.program.put(5).put(r.now).ask();
                std::vector<uint64_t> ours = r.program.numbers;
                std::sort(gone.begin(), gone.end());
                std::sort(ours.begin(), ours.end());
                if (gone != ours) fail("what is too old");
                break;
            }
            default: {
                std::vector<kv::Store::Live> list = t.store->live(int64_t(r.now));
                std::vector<uint64_t> ours = r.live();
                std::vector<std::pair<uint64_t, uint64_t>> a, b;
                for (const auto& l : list) a.push_back({l.uid, uint64_t(l.last_used)});
                for (size_t i = 0; i + 1 < ours.size(); i += 2) b.push_back({ours[i], ours[i + 1]});
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                if (a != b) fail("the list of what there is");
                if (r.below(2)) break;
                std::vector<kv::Store::Live> keep;
                for (const auto& l : list) {
                    if (r.below(6) == 0) continue;
                    keep.push_back(l);
                    if (r.below(4) == 0) keep.back().last_used += int64_t(r.below(5));
                }
                (void)t.store->retain(keep.data(), keep.size());
                r.program.put(6).put(2 * keep.size());
                for (const auto& l : keep) r.program.put(l.uid).put(uint64_t(l.last_used));
                r.program.ask();
                break;
            }
            }
        }
        for (Job& j : jobs) t.writer->submit(std::move(j.theirs));
        if (!t.writer->drain(60000, true)) fail("the C++ doesn't end");
        t.writer->kick();
        while (!t.writer->swept()) std::this_thread::sleep_for(std::chrono::microseconds(200));
        r.program.put(9).ask();
        while (r.step(0)) {}
        compare(r, t, "after a turn");
        known = t.store->uids();
        if (r.below(5)) continue;

        // Both start again, sometimes with a file that isn't as they left it.
        t.close();
        const std::string path = kv::Store::file_path(dir, 0);
        auto poke = [&](size_t at, const uint8_t* p, size_t n) {
            write_file(path, at, p, n);
            std::memcpy(r.disk.now.data() + at, p, n);
        };
        for (uint64_t more = r.below(4); more > 0 && !known.empty(); --more) {
            const auto d = r.described(known[r.below(known.size())]);
            if (d.empty()) continue;
            const size_t entry = kv::Store::entry_offset(uint32_t(d[0]));
            const uint8_t flip = uint8_t(1u << r.below(8));
            switch (r.below(4)) {
            case 0: { // a byte of an entry
                const size_t at = entry + 8 + r.below(kv::kEntryBytes - 8);
                const uint8_t v = r.disk.now[at] ^ flip;
                poke(at, &v, 1);
                ++r.broken;
                break;
            }
            case 1: { // a byte of the bitmap
                const size_t at = kv::kBitmapOffset + r.below(r.blocks / 8 + 1);
                const uint8_t v = r.disk.now[at] ^ flip;
                // Bits after the last block belong to nobody, and stay clear.
                if ((at - kv::kBitmapOffset) * 8 + 8 <= r.blocks) poke(at, &v, 1);
                break;
            }
            case 2: { // a byte of the usage table
                const size_t at = kv::kUsageOffset + d[0] * 32 + r.below(24);
                const uint8_t v = r.disk.now[at] ^ flip;
                poke(at, &v, 1);
                break;
            }
            default: { // the entry once more, elsewhere
                const size_t at = kv::Store::entry_offset(uint32_t(r.below(kv::kMaxRecords)));
                if (at == entry) break;
                const Bytes copy(r.disk.now.begin() + long(entry), r.disk.now.begin() + long(entry + kv::kEntryBytes));
                bool taken = false;
                for (uint64_t uid : known) {
                    const auto o = r.described(uid);
                    taken |= !o.empty() && kv::Store::entry_offset(uint32_t(o[0])) == at;
                }
                if (!taken && at < entry) break; // which of two equal ones the C++ takes isn't fixed
                if (!taken) break;
                poke(at, copy.data(), copy.size());
                ++r.broken;
                break;
            }
            }
        }
        r.disk.safe = r.disk.now;
        t.open(false);
        r.start();
        t.writer->kick();
        while (!t.writer->swept()) std::this_thread::sleep_for(std::chrono::microseconds(200));
        r.program.put(9).ask();
        while (r.step(0)) {}
        compare(r, t, "after a start");
        known = t.store->uids();
    }
    if (const char* keep = std::getenv("KEEP")) {
        const std::string path = kv::Store::file_path(keep, 0);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f || std::fwrite(r.disk.now.data(), 1, r.disk.now.size(), f) != r.disk.now.size() || std::fclose(f)) {
            fail("write " + path);
        }
        uint64_t bytes = 0;
        for (uint64_t uid : known) bytes += r.payload[uid];
        std::printf("%s has %zu records with %llu bytes\n", path.c_str(), known.size(), (unsigned long long)bytes);
    }
    t.close();
    std::free(t.staging);
}

// ---- The power fails ----

struct Seen {
    std::map<uint64_t, kv::Record> records;
};

// What is on the disk has to be right without any help from us.
static Seen inspect(Round& r, const Bytes& all, const char* when) {
    Seen seen;
    uint8_t* expected = r.block;
    for (uint32_t e = 0; e < kv::kMaxRecords; ++e) {
        kv::Record rec;
        const uint8_t* p = all.data() + kv::Store::entry_offset(e);
        if (std::memcmp(p, kv::kEntryMagic, 8) != 0 || !kv::Store::decode_entry(p, e, r.blocks, &rec)) continue;
        for (uint32_t i = 0; i < rec.blocks.size(); ++i) {
            const uint8_t* have = all.data() + kv::kDataOffset + size_t(rec.blocks[i]) * kMiB;
            block_of(rec.m.uid, rec.m.payload_bytes, i, expected);
            if (std::memcmp(have, expected, kMiB) != 0) {
                fail(std::string(when) + ": an entry describes a block that has other data");
            }
            if (kv::block_crc(have) != rec.crc[i]) fail(std::string(when) + ": a CRC");
        }
        seen.records[rec.m.uid] = rec;
    }
    for (uint32_t b = 0; b < r.blocks; ++b) {
        const uint8_t* p = all.data() + kv::kDataOffset + size_t(b) * kMiB;
        const bool zero = p[0] == 0 && std::memcmp(p, p + 1, kMiB - 1) == 0;
        const bool bit = (all[kv::kBitmapOffset + b / 8] >> (b % 8)) & 1u;
        if (!zero && !bit) fail(std::string(when) + ": a block with data has no bit");
    }
    return seen;
}

static void alone(Round& r, uint64_t seed) {
    r.random.seed(seed);
    r.blocks = uint32_t(8 + r.below(17));
    r.ttl = r.below(3) ? int64_t(20 + r.below(60)) : 0;
    r.disk = Disk{Bytes(r.bytes(), 0), Bytes(r.bytes(), 0), {}};
    r.numbered.clear();
    r.payload.clear();
    r.start();
    std::set<uint64_t> there;
    auto count = [&] { // the numbers of the jobs, in the order of their calls
        return r.numbered.empty() ? 0 : r.numbered.back().first;
    };
    uint64_t seq = 0;
    (void)count;
    for (int life = 0; life < 4; ++life) {
        const int odds = r.below(3) ? 0 : int(4 + r.below(30));
        for (uint64_t more = r.below(120); more > 0; --more) {
            if (r.below(4)) { (void)r.step(odds); continue; }
            ++r.calls;
            r.now += r.below(6);
            auto some = [&]() -> uint64_t { return 1 + r.below(r.next_uid + 1); };
            switch (r.below(9)) {
            case 0: case 1: case 2: case 3: case 4: {
                const kv::RecordMeta m = r.meta();
                std::vector<uint64_t> replaces;
                while (r.below(3) == 0) replaces.push_back(some());
                if (r.reserve(m, uint32_t(r.below(4)), replaces)) { r.numbered.push_back({++seq, m.uid}); ++r.stored; }
                break;
            }
            case 5: r.program.put(2).put(r.below(6) == 0 ? 64 : r.below(4)).ask(); break;
            case 6: r.program.put(3).put(some()).ask(); break;
            case 7: r.program.put(5).put(r.now).ask(); break;
            default: {
                const std::vector<uint64_t> list = r.live();
                std::vector<uint64_t> keep;
                for (size_t i = 0; i + 1 < list.size(); i += 2) {
                    if (r.below(8)) keep.insert(keep.end(), {list[i], list[i + 1]});
                }
                r.program.put(6).put(keep.size());
                for (uint64_t v : keep) r.program.put(v);
                r.program.ask();
                break;
            }
            }
        }
        // What is stored now has to be found again.
        there.clear();
        const std::vector<uint64_t> list = r.live();
        for (size_t i = 0; i + 1 < list.size(); i += 2) if (!r.described(list[i]).empty()) there.insert(list[i]);
        r.disk.settle(r.random, r.below(6) == 0);
        r.disk.now = r.disk.safe;
        const Seen seen = inspect(r, r.disk.now, "after a crash");
        for (uint64_t uid : there) if (!seen.records.count(uid)) fail("a stored record is gone after a crash");
        r.start(r.below(8) == 0);
        const std::vector<uint64_t> again = r.live();
        if (again.size() != 2 * seen.records.size()) fail("not all records are found after a crash");
        seq = 0;
        for (const auto& [uid, rec] : seen.records) seq = std::max(seq, rec.m.seq);
        r.numbered.clear();
        if (r.below(3) == 0) { // all is cleaned up if there is time
            while (r.step(0)) {}
            r.disk.sync();
            const Seen after = inspect(r, r.disk.now, "after cleaning up");
            std::set<uint32_t> owned;
            for (const auto& [uid, rec] : after.records) owned.insert(rec.blocks.begin(), rec.blocks.end());
            for (uint32_t b = 0; b < r.blocks; ++b) {
                const uint8_t* p = r.disk.now.data() + kv::kDataOffset + size_t(b) * kMiB;
                if (owned.count(b)) continue;
                if (p[0] != 0 || std::memcmp(p, p + 1, kMiB - 1) != 0) fail("a block that nobody has isn't zero");
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "shelf_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    const uint64_t seed = std::strtoull(argv[2], nullptr, 10);
    char dir[] = "/dev/shm/shelfXXXXXX";
    if (!::mkdtemp(dir)) fail("mkdtemp");
    Program program(argv[3]);
    Round one(program), two(program);
    for (long i = 0; i < rounds; ++i) both(one, seed * 1000003 + uint64_t(i), dir);
    for (long i = 0; i < rounds; ++i) alone(two, seed * 2000003 + uint64_t(i));
    (void)::unlink(kv::Store::file_path(dir, 0).c_str());
    (void)::rmdir(dir);
    std::printf("with the C++: %ld rounds, %ld calls, %ld records reserved, %ld evicted, %ld steps, %ld starts, "
                "%ld damaged entries, %ld calls that differ on purpose\n",
                rounds, one.calls, one.stored, one.evictions, one.steps, one.starts, one.broken, one.on_purpose);
    std::printf("with crashes: %ld rounds, %ld calls, %ld records reserved, %ld steps, %ld that failed, "
                "%ld crashes\n", rounds, two.calls,
                two.stored, two.steps, two.failures, two.starts - rounds);
    return 0;
}
