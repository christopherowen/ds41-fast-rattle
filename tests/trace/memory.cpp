// Another free memory than the computer has: `TRACE_MEMINFO=FILE LD_PRELOAD=libmemory.so PROGRAM` reads FILE instead of
// `/proc/meminfo`. The mover fills nearly all free memory with rows of the Engram, and a test must not do that.
//
// Before the weights come, more has to be free, and less with each piece of memory that is taken. The stand-in for the
// driver says how much more, see `pages.hpp`. TRACE_LATE=N: if it gets more, the program sees that only when it has
// looked N more times.
//
// With TRACE_CLOCK=1 all clocks stand still until the weights come. So two programs that take a seed from different
// clocks have the same one.
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

static std::mutex lock;
static long long more = 0, seen = 0;        // KiB
static int looks = 0;                       // that still see the old number
static std::atomic<bool> stands{false};

using Open = int (*)(const char*, int, ...);
template <class F> static F next(const char* name) { return reinterpret_cast<F>(dlsym(RTLD_NEXT, name)); }

static const char* other() {
    static const char* const path = std::getenv("TRACE_MEMINFO");
    return path ? path : "/proc/meminfo";
}

// What the file says, with so many KiB more in the lines about free memory.
static std::string text(long long kib) {
    std::string all, line;
    char bytes[4096];
    // The stand-in for the disk has an `open` and a `close` too, and may not be ready yet. This uses neither.
    std::FILE* const file = std::fopen(other(), "re");
    for (size_t n; file && (n = std::fread(bytes, 1, sizeof bytes, file)) > 0;) all.append(bytes, n);
    if (file) std::fclose(file);
    for (const char* name : {"MemFree:", "MemAvailable:"}) {
        const size_t at = all.find(name);
        if (at == std::string::npos) continue;
        const size_t from = all.find_first_of("0123456789", at), to = all.find_first_not_of("0123456789", from);
        all.replace(from, to - from, std::to_string(std::stoll(all.substr(from, to - from)) + kib));
    }
    return all;
}

// So much more is free from now on. No if that is less than nothing.
extern "C" bool trace_free_kib(long long kib) {
    static const int late = std::getenv("TRACE_LATE") ? std::atoi(std::getenv("TRACE_LATE")) : 0;
    static const char* const clock = std::getenv("TRACE_CLOCK");
    const std::lock_guard<std::mutex> guard(lock);
    stands = clock && *clock == '1' && kib != 0;
    looks = kib > more && more != 0 && kib != 0 ? late : 0;
    if (kib <= more || looks == 0) seen = kib;
    more = kib;
    static const std::string file = text(0);
    const size_t at = file.find("MemAvailable:");
    return at == std::string::npos || std::atoll(file.c_str() + at + 13) + kib >= 0;
}

static int open_other(const char* name, const char* path, int flags, mode_t mode) {
    if (std::strcmp(path, "/proc/meminfo") && std::strcmp(path, other())) return next<Open>(name)(path, flags, mode);
    const std::lock_guard<std::mutex> guard(lock);
    if (looks > 0 && --looks == 0) seen = more;
    if (seen == 0) return next<Open>(name)(other(), flags, mode);
    const std::string now = text(seen);
    const int file = memfd_create("meminfo", flags & O_CLOEXEC ? MFD_CLOEXEC : 0);
    if (file < 0 || write(file, now.data(), now.size()) != static_cast<ssize_t>(now.size())) return -1;
    lseek(file, 0, SEEK_SET);
    return file;
}

static mode_t mode_of(int flags, va_list rest) { return flags & (O_CREAT | O_TMPFILE) ? va_arg(rest, mode_t) : 0; }

extern "C" int open(const char* path, int flags, ...) {
    va_list rest; va_start(rest, flags); const mode_t mode = mode_of(flags, rest); va_end(rest);
    return open_other("open", path, flags, mode);
}

extern "C" int open64(const char* path, int flags, ...) {
    va_list rest; va_start(rest, flags); const mode_t mode = mode_of(flags, rest); va_end(rest);
    return open_other("open64", path, flags, mode);
}

extern "C" int clock_gettime(clockid_t which, timespec* time) noexcept {
    static const auto real = next<int (*)(clockid_t, timespec*)>("clock_gettime");
    if (!stands) return real(which, time);
    *time = {1000000, 0};
    return 0;
}
