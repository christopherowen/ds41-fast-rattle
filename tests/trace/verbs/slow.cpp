// A clock that goes slower: `RING_SLOW=100 LD_PRELOAD=libslow.so PROGRAM`. The ring gives up if another rank sends
// nothing for 5 s. When the kernels are interpreted, a big sum takes longer than that.
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <time.h>

extern "C" int clock_gettime(clockid_t which, timespec* now) noexcept {
    using Read = int (*)(clockid_t, timespec*);
    static const Read real = reinterpret_cast<Read>(dlsym(RTLD_NEXT, "clock_gettime"));
    static const char* const told = getenv("RING_SLOW");
    static const uint64_t slower = told ? strtoull(told, nullptr, 10) : 1;
    const int result = real(which, now);
    if (result == 0 && which == CLOCK_MONOTONIC && slower > 1) {
        const uint64_t all = (uint64_t(now->tv_sec) * 1000000000 + uint64_t(now->tv_nsec)) / slower;
        now->tv_sec = time_t(all / 1000000000);
        now->tv_nsec = long(all % 1000000000);
    }
    return result;
}
