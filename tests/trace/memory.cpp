// Another free memory than the computer has: `TRACE_MEMINFO=FILE LD_PRELOAD=libmemory.so PROGRAM` reads FILE instead of
// `/proc/meminfo`. The mover fills nearly all free memory with rows of the Engram, and a test must not do that.
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>

static int open_other(const char* name, const char* path, int flags, mode_t mode) {
    using Open = int (*)(const char*, int, ...);
    const Open next = reinterpret_cast<Open>(dlsym(RTLD_NEXT, name));
    const char* const other = std::getenv("TRACE_MEMINFO");
    return next(other && !std::strcmp(path, "/proc/meminfo") ? other : path, flags, mode);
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
