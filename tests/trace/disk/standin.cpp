// A stand-in for io_uring, for programs that can't have the real one: `LD_PRELOAD=libdisk.so PROGRAM`.
//
// It takes the three system calls of io_uring and the mappings of its queues, reads from the real file, and answers in
// any order, a few at a time. All else goes on to the C library, and what touches a file in DISK_ROOT is written down.
// It refuses what the kernel refuses, and says WRONG if a program does what no program may do: ask for a read into
// memory that it frees before the answer, or that isn't aligned, or read an answer that isn't there.
//
//   DISK_ROOT=PATH     only files below this one are written down
//   DISK_SEED=N        the order of the answers, and how many come at a time
//   DISK_TRACE=FILE    each call, with addresses as places in buffers that the program has named
//   DISK_SLOW=1        answers come late unless there are 8 of them, as some disks do it
//   DISK_FAIL=WHAT:N   the Nth time something goes wrong. A call: `setup`, `register`, `mmap`, `enter`, `open`. A read
//   of
//                      the ring: `eio`, `short`, `twice` (two answers), `stranger` (an answer to nothing), `stuck` (no
//                      answer until it is cancelled), `dead` (no answer ever, and the bytes come late). A call of
//                      `enter`: `partial` (it takes only some requests), `intr`, `again`, `busy` (it takes some, one of
//                      which is stuck, and no more until the program wants something cancelled). And once the program
//                      says "begin": `pread`, `pwrite`, `fdatasync`, `half_pread` and `half_pwrite` (these do only half
//                      of it), `eintr`
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <malloc.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

struct Request {
    uint8_t opcode, flags; uint16_t priority; int32_t fd; uint64_t off, addr; uint32_t len, more; uint64_t name;
    uint16_t buffer, person; int32_t splice; uint64_t rest[2];
};
struct Answer { uint64_t name; int32_t got; uint32_t flags; };
struct Places { uint32_t at[8]; uint64_t user; };
struct Parameters {
    uint32_t entries, answers, flags, cpu, idle, features, other, reserved[3]; Places asked, answered;
};
struct Until { uint64_t signals; uint32_t signals_len, least; const timespec* time; };
static_assert(sizeof(Request) == 64 && sizeof(Answer) == 16 && sizeof(Parameters) == 120);

enum class Fate { kGood, kIoError, kShort, kTwice, kStranger, kStuck, kDead };
struct Flying { Request request; Fate fate; };
struct Ring {
    uint32_t entries = 0, answers = 0;
    uint8_t* queues = nullptr; size_t queues_len = 0;
    Request* requests = nullptr; size_t requests_len = 0;
    Parameters found{};
    std::vector<iovec> buffers;
    std::vector<Flying> flying;
    uint32_t* word(uint32_t at) { return reinterpret_cast<uint32_t*>(queues + at); }
};

std::recursive_mutex g_lock;
std::map<int, Ring> g_rings;
std::vector<Flying> g_late;       // Rings that are closed don't end these.
std::map<int, std::string> g_files;
struct Name { std::string name; uint64_t start, len; };
std::vector<Name> g_names;
FILE* g_trace = nullptr;
uint64_t g_random = 1;
std::string g_fail, g_root;
uint64_t g_nth = 0, g_count = 0;
bool g_slow = false, g_ready = false, g_over = false, g_begun = false;
thread_local bool g_inside = false;   // What this file calls itself goes to the C library.

template <typename F> F next(const char* name) { return reinterpret_cast<F>(dlsym(RTLD_NEXT, name)); }

uint64_t below(uint64_t n) {
    g_random ^= g_random << 13; g_random ^= g_random >> 7; g_random ^= g_random << 17;
    return (g_random * 0x2545F4914F6CDD1Dull >> 32) % n;
}
void trace(const char* format, ...) {
    if (!g_trace) return;
    va_list list; va_start(list, format); vfprintf(g_trace, format, list); va_end(list);
    fputc('\n', g_trace); fflush(g_trace);
}
void wrong(const char* format, ...) {
    char text[200];
    va_list list; va_start(list, format); vsnprintf(text, sizeof text, format, list); va_end(list);
    printf("[disk] WRONG %s\n", text); fflush(stdout);
    trace("WRONG %s", text);
}
bool fails(const char* what) {
    if (g_fail != what || ++g_count != g_nth) return false;
    trace("FAIL %s", what);
    return true;
}

struct Inside {
    std::lock_guard<std::recursive_mutex> hold{g_lock};
    bool before = g_inside;
    Inside() {
        g_inside = true;
        if (g_ready) return;
        g_ready = true;
        const auto text = [](const char* name) {
            const char* found = getenv(name); return std::string(found ? found : "");
        };
        g_random = strtoull(text("DISK_SEED").c_str(), nullptr, 10) * 0x9E3779B97F4A7C15ull | 1;
        g_root = text("DISK_ROOT"); g_slow = text("DISK_SLOW") == "1";
        if (const std::string fail = text("DISK_FAIL"); !fail.empty()) {
            g_fail = fail.substr(0, fail.find(':')); g_nth = strtoull(fail.c_str() + fail.find(':') + 1, nullptr, 10);
        }
        if (const std::string path = text("DISK_TRACE"); !path.empty()) g_trace = fopen(path.c_str(), "w");
    }
    ~Inside() { g_inside = before; }
};

std::string place(uint64_t address) {
    for (const Name& name : g_names) if (address >= name.start && address - name.start < name.len)
        return name.name + "+" + std::to_string(address - name.start);
    return "?";
}

ssize_t real_pread(int fd, void* to, size_t len, off_t at) {
    static const auto call = next<ssize_t (*)(int, void*, size_t, off_t)>("pread"); return call(fd, to, len, at);
}

void put_answer(Ring& ring, uint64_t name, int32_t got) {
    uint32_t* tail = ring.word(ring.found.answered.at[1]);
    const uint32_t head = __atomic_load_n(ring.word(ring.found.answered.at[0]), __ATOMIC_ACQUIRE);
    if (*tail - head >= ring.answers) return wrong("too many answers");
    reinterpret_cast<Answer*>(ring.queues + ring.found.answered.at[5])[*tail & (ring.answers - 1)] = {name, got, 0};
    __atomic_store_n(tail, *tail + 1, __ATOMIC_RELEASE);
}

// Reads what the file has of a request, and gives the program so much of it. Returns how much that was.
int32_t write_bytes(const Request& request, uint32_t len) {
    // `O_DIRECT` needs whole sectors, so half a read is made of a whole one.
    std::string bytes(request.len + 4096, 0);
    char* aligned = bytes.data() + (4096 - reinterpret_cast<uintptr_t>(bytes.data()) % 4096);
    const ssize_t got = real_pread(request.fd, aligned, request.len, off_t(request.off));
    if (got < 0) { wrong("the real file can't be read at %lu", request.off); return -5; }
    len = std::min(len, uint32_t(got));
    memcpy(reinterpret_cast<void*>(request.addr), aligned, len);
    return int32_t(len);
}

void end_one(Ring& ring, size_t at) {
    const Flying one = ring.flying[at];
    ring.flying.erase(ring.flying.begin() + long(at));
    const Request& request = one.request;
    if (request.opcode == 14) return put_answer(ring, request.name, request.fd);
    if (one.fate == Fate::kIoError) return put_answer(ring, request.name, -EIO);
    const int32_t got = write_bytes(request, one.fate == Fate::kShort ? request.len / 2 : request.len);
    put_answer(ring, request.name, got);
    if (one.fate == Fate::kTwice) put_answer(ring, request.name, got);
    if (one.fate == Fate::kStranger) put_answer(ring, request.name + 100000, got);
}

bool can_end(const Flying& one) { return one.fate != Fate::kStuck && one.fate != Fate::kDead; }
bool end_any(Ring& ring) {
    std::vector<size_t> all;
    for (size_t i = 0; i < ring.flying.size(); ++i) if (can_end(ring.flying[i])) all.push_back(i);
    if (all.empty()) return false;
    end_one(ring, all[below(all.size())]);
    return true;
}

void take(Ring& ring, Request request) {
    if (request.opcode == 14) {
        trace("cancel name=%lx all=%u", request.addr, request.more);
        int32_t ended = -ENOENT;
        for (size_t i = 0; i < ring.flying.size();) {
            Flying& one = ring.flying[i];
            if (one.request.name != request.addr || one.request.opcode == 14) { ++i; continue; }
            if (one.fate == Fate::kDead) { ended = -EALREADY; ++i; continue; }
            put_answer(ring, one.request.name, -ECANCELED);
            ring.flying.erase(ring.flying.begin() + long(i));
            ended = request.more ? (ended < 0 ? 1 : ended + 1) : 0;
            if (!request.more) break;
        }
        request.fd = ended;
        ring.flying.push_back({request, Fate::kGood});
        return;
    }
    trace("read name=%lx from=%lu len=%u to=%s buffer=%d", request.name, request.off, request.len,
        place(request.addr).c_str(), request.opcode == 4 ? int(request.buffer) : -1);
    if (request.opcode != 4 && request.opcode != 22) return wrong("operation %d", request.opcode);
    if (!g_files.count(request.fd)) return wrong("a read from no file");
    if (request.off % 4096 || request.addr % 4096 || request.len % 4096 || request.len == 0 || request.len > 128 * 1024)
        wrong("a read of %u at %lu into %lx", request.len, request.off, request.addr);
    if (request.opcode == 4) {
        const bool fits = request.buffer < ring.buffers.size()
            && request.addr >= uint64_t(ring.buffers[request.buffer].iov_base) &&
            request.addr + request.len <= uint64_t(ring.buffers[request.buffer].iov_base)
                + ring.buffers[request.buffer].iov_len;
        if (!fits) wrong("a read outside of buffer %d", request.buffer);
    }
    Fate fate = Fate::kGood;
    const std::pair<const char*, Fate> fates[] = {{"eio", Fate::kIoError}, {"short", Fate::kShort}, {"twice",
        Fate::kTwice}, {"stranger", Fate::kStranger}, {"stuck", Fate::kStuck}, {"dead", Fate::kDead}};
    for (const auto& [name, it] : fates) if (fails(name)) fate = it;
    // The kernel keeps the file for as long as a read needs it.
    if (fate == Fate::kStuck || fate == Fate::kDead) request.fd = dup(request.fd);
    ring.flying.push_back({request, fate});
}

bool g_busy = false;

long enter(int fd, uint32_t submit, uint32_t wait, uint32_t flags, const void* extra, size_t extra_len) {
    const auto found = g_rings.find(fd);
    if (found == g_rings.end()) { errno = EBADF; return -1; }
    Ring& ring = found->second;
    const Until* until = static_cast<const Until*>(extra);
    const bool timed = (flags & 8) != 0;
    if (timed && (extra_len != sizeof(Until) || !until || !until->time || until->least != 0)) {
        errno = EINVAL; return -1;
    }
    // How long is chance, but it is never more than 15 seconds, and never nothing. ds41-fast waits a millisecond at least. The
    // port looks for answers every 8 ms, and the last time only for what is left of the 15 seconds.
    if (timed && (until->time->tv_sec > 15 || (until->time->tv_sec == 0 && until->time->tv_nsec <= 0)))
        wrong("a strange time");
    if (submit > 0 && g_busy) {
        const uint32_t last = (__atomic_load_n(ring.word(ring.found.asked.at[1]), __ATOMIC_ACQUIRE) - 1)
            & (ring.entries - 1);
        g_busy = ring.requests[ring.word(ring.found.asked.at[6])[last]].opcode != 14;
        if (g_busy) { usleep(1000); errno = EBUSY; return -1; }
    }
    trace("enter submit=%u wait=%u flags=%x", submit, wait, flags);
    if (fails("intr")) { errno = EINTR; return -1; }
    if (fails("again")) { errno = below(2) ? EAGAIN : EBUSY; return -1; }
    uint32_t* head = ring.word(ring.found.asked.at[0]);
    const uint32_t tail = __atomic_load_n(ring.word(ring.found.asked.at[1]), __ATOMIC_ACQUIRE);
    if (tail - *head > ring.entries) wrong("%u requests in a queue of %u", tail - *head, ring.entries);
    if (submit > tail - *head) wrong("%u requests asked for, but there are %u", submit, tail - *head);
    uint32_t count = std::min(submit, tail - *head);
    const bool breaks = fails("enter"), gets_busy = count > 1 && fails("busy");
    if (count > 1 && (breaks || gets_busy || fails("partial") || (g_fail != "calm" && below(12) == 0)))
        count = 1 + uint32_t(below(count - 1));
    else if (breaks) count = 0;
    std::vector<Request> taken;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = ring.word(ring.found.asked.at[6])[(*head + i) & (ring.entries - 1)];
        if (at >= ring.entries) { wrong("request %u", at); continue; }
        taken.push_back(ring.requests[at]);
    }
    __atomic_store_n(head, *head + count, __ATOMIC_RELEASE);
    for (const Request& request : taken) take(ring, request);
    if (gets_busy) {
        ring.flying.back().fate = Fate::kStuck; ring.flying.back().request.fd = dup(ring.flying.back().request.fd);
        g_busy = true;
    }
    if (g_slow && ring.flying.size() % 8 != 0) usleep(1000);
    if (breaks) { errno = EIO; return -1; }
    // Some answers come on their own, and the kernel waits until there are enough.
    for (uint64_t more = below(1 + ring.flying.size()); more > 0 && (wait == 0 || below(2)); --more) if (!end_any(ring))
        break;
    const auto ready = [&] {
        return *ring.word(ring.found.answered.at[1])
            - __atomic_load_n(ring.word(ring.found.answered.at[0]), __ATOMIC_ACQUIRE);
    };
    while ((flags & 1) && ready() < wait && end_any(ring)) {}
    if ((flags & 1) && ready() < wait && count == 0) {
        if (!timed) wrong("this would wait for ever");
        errno = ETIME;
        return -1;
    }
    return count;
}

long setup(uint32_t entries, Parameters* found) {
    trace("setup entries=%u flags=%x", entries, found->flags);
    if (fails("setup")) { errno = EPERM; return -1; }
    Ring ring;
    ring.entries = 1; while (ring.entries < entries) ring.entries *= 2;
    ring.answers = 2 * ring.entries;
    // The places are the kernel's business, so they differ from run to run.
    const uint32_t gap = uint32_t(64 << below(3)), lists = 16 * gap;
    ring.found = *found;
    ring.found.entries = ring.entries; ring.found.answers = ring.answers; ring.found.features = 0x3FFF;
    ring.found.asked = {{0, gap, 2 * gap, 2 * gap + 4, 2 * gap + 8, 2 * gap + 12, lists + ring.answers * 16, 0}, 0};
    ring.found.answered = {{4 * gap, 5 * gap, 6 * gap, 6 * gap + 4, 6 * gap + 8, lists, 6 * gap + 12, 0}, 0};
    ring.queues_len = (lists + ring.answers * 16 + ring.entries * 4 + 4095) / 4096 * 4096;
    ring.requests_len = (ring.entries * 64 + 4095) / 4096 * 4096;
    const auto pages = [](size_t len) {
        return mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    };
    ring.queues = static_cast<uint8_t*>(pages(ring.queues_len));
    ring.requests = static_cast<Request*>(pages(ring.requests_len));
    memset(static_cast<void*>(ring.requests), 0xEE, ring.requests_len);
    // The queues may have been counted on for a while.
    const uint32_t start = below(2) ? 0xFFFFFF00u : 0;
    for (const Places* places : {&ring.found.asked, &ring.found.answered}) *ring.word(places->at[0])
        = *ring.word(places->at[1]) = start;
    *ring.word(ring.found.asked.at[2]) = ring.entries - 1; *ring.word(ring.found.asked.at[3]) = ring.entries;
    *ring.word(ring.found.answered.at[2]) = ring.answers - 1; *ring.word(ring.found.answered.at[3]) = ring.answers;
    *found = ring.found;
    const int fd = open("/dev/null", O_RDWR | O_CLOEXEC);
    g_rings[fd] = ring;
    return fd;
}

long registers(int fd, uint32_t what, const void* list, uint32_t count) {
    const auto found = g_rings.find(fd);
    if (found == g_rings.end()) { errno = EBADF; return -1; }
    if (what == 1) { found->second.buffers.clear(); return 0; }
    std::string text;
    const iovec* parts = static_cast<const iovec*>(list);
    for (uint32_t i = 0; i < count; ++i) text += " " + std::to_string(parts[i].iov_len);
    trace("register%s", text.c_str());
    if (what != 0) { wrong("register %u", what); errno = EINVAL; return -1; }
    if (fails("register")) { errno = ENOMEM; return -1; }
    found->second.buffers.assign(parts, parts + count);
    if (count == 2) g_names.push_back({"scratch", uint64_t(parts[1].iov_base), parts[1].iov_len});
    return 0;
}

int opened(const char* path, int flags, int fd) {
    if (g_root.empty() || strncmp(path, g_root.c_str(), g_root.size()) != 0) return fd;
    trace("open %s%s%s%s%s%s", path + g_root.size(), flags & O_DIRECT ? " direct" : "",
        (flags & O_ACCMODE) == O_RDWR ? " write" : "", flags & O_CREAT ? " create" : "",
          flags & O_NOFOLLOW ? " nofollow" : "", fd < 0 ? " refused" : "");
    if (fd >= 0) g_files[fd] = path + g_root.size();
    return fd;
}
int open_any(const char* name, const char* path, int flags, mode_t mode) {
    const auto real = next<int (*)(const char*, int, ...)>(name);
    if (g_inside) return real(path, flags, mode);
    const Inside inside;
    if (!g_root.empty() && strncmp(path, g_root.c_str(), g_root.size()) == 0 && fails("open")) {
        errno = EINVAL; return opened(path, flags, -1);
    }
    return opened(path, flags, real(path, flags, mode));
}

void check_free(const void* start, size_t len) {
    const auto check = [&](const std::vector<Flying>& all) {
        for (const Flying& one : all) if (one.request.opcode != 14 && one.request.addr < uint64_t(start) + len
            && uint64_t(start) < one.request.addr
            + one.request.len) return wrong("memory is given back that a read still writes to");
    };
    check(g_late);
    for (const auto& [fd, ring] : g_rings) check(ring.flying);
}

// What nobody could cancel comes now.
void end_late() {
    for (const Flying& one : g_late) write_bytes(one.request, one.request.len);
    if (!g_late.empty()) trace("late %zu", g_late.size());
    g_late.clear();
}

struct End { ~End() { g_over = true; } } g_end;

}  // namespace

extern "C" {

long syscall(long number, ...) {
    va_list list; va_start(list, number);
    long a[6]; for (long& it : a) it = va_arg(list, long);
    va_end(list);
    if (number == SYS_io_uring_setup) {
        const Inside inside; return setup(uint32_t(a[0]), reinterpret_cast<Parameters*>(a[1]));
    }
    if (number == SYS_io_uring_enter) {
        long got; int error;
        {
            const Inside inside;
            got = enter(int(a[0]), uint32_t(a[1]), uint32_t(a[2]), uint32_t(a[3]), reinterpret_cast<const void*>(a[4]),
                size_t(a[5]));
            error = errno;
        }
        // A short wait takes its time, and others go on meanwhile. A long one is over at once, so that no test takes 15 seconds
        // for each read that never ends.
        if (got < 0 && error == ETIME) {
            const timespec time = *reinterpret_cast<const Until*>(a[4])->time;
            if (time.tv_sec == 0 && time.tv_nsec <= 10000000) nanosleep(&time, nullptr);
        }
        errno = error;
        return got;
    }
    if (number == SYS_io_uring_register) {
        const Inside inside;
        return registers(int(a[0]), uint32_t(a[1]), reinterpret_cast<const void*>(a[2]), uint32_t(a[3]));
    }
    // With a `static` a thread that has to wait for the other one's `dlsym` would call `syscall` for that, and so on.
    static std::atomic<long (*)(long, ...)> known;
    auto real = known.load();
    if (!real) known.store(real = next<long (*)(long, ...)>("syscall"));
    return real(number, a[0], a[1], a[2], a[3], a[4], a[5]);
}

static void* map(const char* name, void* at, size_t len, int access, int flags, int fd, off_t offset) {
    if (!g_inside && fd >= 0) {
        const Inside inside;
        if (const auto found = g_rings.find(fd); found != g_rings.end()) {
            Ring& ring = found->second;
            trace("mmap %lx", offset);
            if (fails("mmap")) { errno = ENOMEM; return MAP_FAILED; }
            const bool requests = offset == 0x10000000;
            if (len > (requests ? ring.requests_len : ring.queues_len)) wrong("a mapping of %zu bytes", len);
            return requests ? static_cast<void*>(ring.requests) : ring.queues;
        }
    }
    return next<void* (*)(void*, size_t, int, int, int, off_t)>(name)(at, len, access, flags, fd, offset);
}
void* mmap(void* at, size_t len, int access, int flags, int fd, off_t offset) {
    return map("mmap", at, len, access, flags, fd, offset);
}
void* mmap64(void* at, size_t len, int access, int flags, int fd, off_t offset) {
    return map("mmap64", at, len, access, flags, fd, offset);
}

int open(const char* path, int flags, ...) {
    va_list list; va_start(list, flags); const mode_t mode = flags & O_CREAT ? va_arg(list, mode_t) : 0; va_end(list);
    return open_any("open", path, flags, mode);
}
int open64(const char* path, int flags, ...) {
    va_list list; va_start(list, flags); const mode_t mode = flags & O_CREAT ? va_arg(list, mode_t) : 0; va_end(list);
    return open_any("open64", path, flags, mode);
}

int close(int fd) {
    static const auto real = next<int (*)(int)>("close");
    if (g_inside) return real(fd);
    const Inside inside;
    if (g_files.erase(fd)) trace("close");
    if (const auto found = g_rings.find(fd); found != g_rings.end()) {
        size_t left = 0;
        for (const Flying& one : found->second.flying) if (one.request.opcode != 14) { ++left; g_late.push_back(one); }
        trace("close ring, %zu left", left);
        // Whoever uses the queues from now on stops.
        mprotect(found->second.queues, found->second.queues_len, PROT_NONE);
        g_rings.erase(found);
    }
    return real(fd);
}

static ssize_t read_any(const char* name, int fd, void* to, size_t len, off_t at) {
    const auto real = next<ssize_t (*)(int, void*, size_t, off_t)>(name);
    if (g_inside) return real(fd, to, len, at);
    const Inside inside;
    if (!g_files.count(fd)) return real(fd, to, len, at);
    trace("pread from=%ld len=%zu to=%s", at, len, place(uint64_t(to)).c_str());
    if (g_begun && fails("pread")) { errno = EIO; return -1; }
    if (g_begun && fails("half_pread")) return real(fd, to, len / 8192 * 4096, at);
    if (g_begun && fails("eintr")) { errno = EINTR; return -1; }
    return real(fd, to, len, at);
}
ssize_t pread(int fd, void* to, size_t len, off_t at) { return read_any("pread", fd, to, len, at); }
ssize_t pread64(int fd, void* to, size_t len, off_t at) { return read_any("pread64", fd, to, len, at); }

static ssize_t write_any(const char* name, int fd, const void* from, size_t len, off_t at) {
    const auto real = next<ssize_t (*)(int, const void*, size_t, off_t)>(name);
    if (g_inside) return real(fd, from, len, at);
    const Inside inside;
    if (!g_files.count(fd)) return real(fd, from, len, at);
    trace("pwrite to=%ld len=%zu", at, len);
    if (g_begun && fails("pwrite")) { errno = EIO; return -1; }
    if (g_begun && fails("half_pwrite")) return real(fd, from, len / 8192 * 4096, at);
    if (g_begun && fails("eintr")) { errno = EINTR; return -1; }
    return real(fd, from, len, at);
}
ssize_t pwrite(int fd, const void* from, size_t len, off_t at) { return write_any("pwrite", fd, from, len, at); }
ssize_t pwrite64(int fd, const void* from, size_t len, off_t at) { return write_any("pwrite64", fd, from, len, at); }

int fdatasync(int fd) {
    static const auto real = next<int (*)(int)>("fdatasync");
    const Inside inside;
    if (!g_files.count(fd)) return real(fd);
    trace("fdatasync");
    if (g_begun && fails("fdatasync")) { errno = EIO; return -1; }
    if (g_begun && fails("eintr")) { errno = EINTR; return -1; }
    return real(fd);
}

// `write(-77, TEXT)` puts a line into the trace. "name NAME ADDRESS LEN" names a buffer, and after "over" the reads
// that nobody could cancel write their bytes.
ssize_t write(int fd, const void* from, size_t len) {
    static const auto real = next<ssize_t (*)(int, const void*, size_t)>("write");
    if (fd != -77) return real(fd, from, len);
    const Inside inside;
    const std::string text(static_cast<const char*>(from), len);
    char name[32]; unsigned long start = 0, size = 0;
    if (sscanf(text.c_str(), "name %31s %lu %lu", name, &start, &size) == 3) g_names.push_back({name, start, size});
    else trace("%s", text.c_str());
    if (text == "begin") g_begun = true;
    if (text == "over") end_late();
    return ssize_t(len);
}

int munmap(void* at, size_t len) {
    static const auto real = next<int (*)(void*, size_t)>("munmap");
    if (g_inside) return real(at, len);
    const Inside inside;
    for (const auto& [fd, ring] : g_rings) if (at == ring.queues || at == ring.requests) return 0;
    if (!g_over) check_free(at, len);
    return real(at, len);
}

void free(void* start) {
    static const auto real = next<void (*)(void*)>("free");
    if (start && !g_inside && g_ready && !g_over) { const Inside inside; check_free(start, malloc_usable_size(start)); }
    real(start);
}

}
