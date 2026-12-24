// Stands between a program and SparkNet: it has the functions of `libsparknet_roce.so` that ds41-fast and the port
// call, passes each call on to the real library, which SPARKNET_REAL names, and writes down what the caller wanted.
//
// SPARKNET_LOG is the file for that. A line starts with what it is about: `mesh`, `host`, or `rank.rail` for a write.
// The slab's address is left out, as it is another one each time, and what goes from CPU to CPU is a checksum of all
// bytes that others get. Questions that have no effect aren't there, as how often they come is chance.
//
// SPARKNET_FAIL=CALL:N lets the Nth call of a function fail, without asking the library.
#include <sparknet.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <string>

namespace {

std::mutex g_lock;
FILE* g_log = nullptr;
void* g_real = nullptr;
int g_rank = -1;
// The memory of the part for the CPUs, and where the bytes to send lie in it.
const uint8_t* g_outgoing = nullptr;
uint64_t g_slot = 0;

const char* setting(const char* name) { const char* value = getenv(name); return value && *value ? value : nullptr; }

void begin() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* path = setting("SPARKNET_REAL");
        g_real = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
        if (!g_real) { fprintf(stderr, "sparknet_log: no library: %s\n", path ? dlerror() : "SPARKNET_REAL"); exit(2); }
        if (const char* log = setting("SPARKNET_LOG")) g_log = fopen(log, "w");
    });
}

template <typename F> F* real(const char* name) {
    begin();
    void* found = dlsym(g_real, name);
    if (!found) { fprintf(stderr, "sparknet_log: no %s\n", name); exit(2); }
    return reinterpret_cast<F*>(found);
}
#define REAL(name) ([] { static auto* const found = real<decltype(name)>(#name); return found; }())

__attribute__((format(printf, 1, 2))) void note(const char* format, ...) {
    begin();
    if (!g_log) return;
    std::lock_guard<std::mutex> hold(g_lock);
    va_list args; va_start(args, format); vfprintf(g_log, format, args); va_end(args);
    fputc('\n', g_log);
    fflush(g_log);
}

bool fails(const char* call) {
    static std::string which;
    static uint64_t nth = 0;
    static std::map<std::string, uint64_t> calls;
    static std::once_flag once;
    std::call_once(once, [] {
        const char* wanted = setting("SPARKNET_FAIL");
        const char* colon = wanted ? strchr(wanted, ':') : nullptr;
        if (colon) { which.assign(wanted, size_t(colon - wanted)); nth = strtoull(colon + 1, nullptr, 10); }
    });
    if (which != call) return false;
    std::lock_guard<std::mutex> hold(g_lock);
    if (++calls[which] != nth) return false;
    if (g_log) fprintf(g_log, "FAIL %s\n", call);
    return true;
}

uint64_t checksum(uint64_t hash, const void* bytes, uint64_t count) {
    const auto* at = static_cast<const uint8_t*>(bytes);
    for (uint64_t i = 0; i < count; ++i) hash = (hash ^ at[i]) * 0x100000001B3ull;
    return hash;
}
// What a kernel asked for with an operation: `GpuDirectRingSlot` in the slab, whose layout both have. The slots follow
// 128 bytes, each has 76 flags of 128 bytes, and the third of these is the request.
const uint8_t* g_slab = nullptr;
void ask(uint64_t seq) {
    static uint64_t last = 0;  // Only one thread writes.
    if (!g_log || seq == last || seq == 0) return;
    last = seq;
    const uint8_t* at = g_slab + 128 + (seq - 1) % 3 * 76 * 128 + 256;
    uint32_t op, flags, width, extra;
    uint64_t items;
    memcpy(&op, at, 4); memcpy(&flags, at + 4, 4); memcpy(&items, at + 8, 8);
    memcpy(&width, at + 16, 4); memcpy(&extra, at + 20, 4);
    note("asked %lx: %u %lu %u %u %u", seq, op, items, width, extra, flags);
}

constexpr uint64_t kStart = 0xCBF29CE484222325ull;

std::string devices(int count, const char* const* names, const uint32_t* networks, const int* prefixes, int stripes,
    const int* routes) {
    std::string text = "devices=";
    char one[80];
    for (int i = 0; i < count; ++i) {
        snprintf(one, sizeof one, "%s(%08x/%d) ", names[i], networks[i], prefixes[i]); text += one;
    }
    text += "stripes=" + std::to_string(stripes) + " routes=";
    for (int i = 0; i < 4 * stripes; ++i) text += std::to_string(routes[i]) + ",";
    return text;
}

}  // namespace

extern "C" {

int sparknet_version_number(void) { return REAL(sparknet_version_number)(); }
int roce_mesh_abi_version(void) { return REAL(roce_mesh_abi_version)(); }
int roce_mesh_blob_size(void) { return REAL(roce_mesh_blob_size)(); }
int roce_abi_version(void) { return REAL(roce_abi_version)(); }
uint64_t roce_blob_bytes(void) { return REAL(roce_blob_bytes)(); }
void roce_set_host_wake(int enabled) { note("wake %d", enabled); REAL(roce_set_host_wake)(enabled); }

roce_mesh_t* roce_mesh_create(int rank, int world, int ring4, void* slab, size_t slab_bytes, int count,
    const char* const* names, const uint32_t* networks, const int* prefixes, int stripes, const int* routes,
    int traffic_class, void* blob, char* err, size_t err_cap) {
    g_rank = rank; g_slab = static_cast<const uint8_t*>(slab);
    note("mesh create rank=%d of %d ring=%d slab=%zu %s class=%d", rank, world, ring4, slab_bytes,
        devices(count, names, networks, prefixes, stripes, routes).c_str(), traffic_class);
    if (fails("mesh_create")) { snprintf(err, err_cap, "as asked"); return nullptr; }
    return REAL(roce_mesh_create)(rank, world, ring4, slab, slab_bytes, count, names, networks, prefixes, stripes,
        routes, traffic_class, blob, err, err_cap);
}
int roce_mesh_connect(roce_mesh_t* m, const void* blobs, size_t bytes) {
    note("mesh connect %zu", bytes);
    return fails("mesh_connect") ? -1 : REAL(roce_mesh_connect)(m, blobs, bytes);
}
int roce_mesh_start(roce_mesh_t* m) {
    note("mesh start"); return fails("mesh_start") ? -1 : REAL(roce_mesh_start)(m);
}
void roce_mesh_destroy(roce_mesh_t* m) { note("mesh destroy"); REAL(roce_mesh_destroy)(m); }
int roce_mesh_post_direct_write(roce_mesh_t* m, int to, uint32_t rail, size_t from, size_t at, size_t bytes,
    size_t flag, uint64_t value, uint64_t name) {
    ask(value);
    note("%d.%u write from=%zu at=%zu bytes=%zu flag=%zu value=%lx name=%lx", to, rail, from, at, bytes, flag, value,
        name);
    return fails("write") ? -1 : REAL(roce_mesh_post_direct_write)(m, to, rail, from, at, bytes, flag, value, name);
}
int roce_mesh_poll_direct_send_cq(roce_mesh_t* m, int to, uint32_t rail, uint64_t* names, int most) {
    return fails("written") ? -1 : REAL(roce_mesh_poll_direct_send_cq)(m, to, rail, names, most);
}
int roce_mesh_post_ctrl_send(roce_mesh_t* m, int to, const void* data, size_t bytes, uint32_t seq) {
    note("mesh send to=%d bytes=%zu seq=%u sum=%lx", to, bytes, seq, checksum(kStart, data, bytes));
    return fails("send") ? -1 : REAL(roce_mesh_post_ctrl_send)(m, to, data, bytes, seq);
}
int roce_mesh_wait_ctrl_send(roce_mesh_t* m, int to, uint32_t seq, int timeout_ms) {
    note("mesh wait to=%d seq=%u", to, seq);
    return fails("sent") ? -1 : REAL(roce_mesh_wait_ctrl_send)(m, to, seq, timeout_ms);
}
int roce_mesh_try_poll_ctrl_recv(roce_mesh_t* m, uint32_t seq, const uint8_t** data, size_t* bytes) {
    if (fails("take")) return -1;
    const int got = REAL(roce_mesh_try_poll_ctrl_recv)(m, seq, data, bytes);
    if (got == 1) note("mesh took seq=%u bytes=%zu", seq, *bytes);
    return got;
}
int roce_mesh_is_ring4(const roce_mesh_t* m) { return REAL(roce_mesh_is_ring4)(m); }
int roce_mesh_failed(const roce_mesh_t* m) { return REAL(roce_mesh_failed)(m); }
const char* roce_mesh_error(const roce_mesh_t* m) { return REAL(roce_mesh_error)(m); }
uint64_t roce_mesh_stat(const roce_mesh_t* m, int which) { return REAL(roce_mesh_stat)(m, which); }

int roce_layout(int world, uint64_t slot, uint64_t* out) {
    return REAL(roce_layout)(world, slot, out);
}
roce_ctx_t* roce_create(int world, int rank, const char* const* names, int count, const int* routes, int stripes,
    const uint32_t* networks, const int* prefixes, int traffic_class, int ring4, void* region, uint64_t region_bytes,
    uint64_t slot, char* err, uint64_t err_len) {
    uint64_t places[7] = {};
    REAL(roce_layout)(world, slot, places);
    g_outgoing = static_cast<const uint8_t*>(region) + places[2]; g_slot = slot;
    // The words behind `places[3]` are the caller's to set. The seventh says how long an exchange may take.
    const auto* words = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(region) + places[3]);
    note("host create rank=%d of %d ring=%d region=%lu slot=%lu patience=%u start=%lu %s class=%d", rank, world, ring4,
        region_bytes, slot, words[SPARKNET_ROCE_CTRL_TIMEOUT_WORD], reinterpret_cast<uintptr_t>(region) % 4096,
        devices(count, names, networks, prefixes, stripes, routes).c_str(), traffic_class);
    if (fails("host_create")) { snprintf(err, err_len, "as asked"); return nullptr; }
    return REAL(roce_create)(world, rank, names, count, routes, stripes, networks, prefixes, traffic_class, ring4,
        region, region_bytes, slot, err, err_len);
}
int roce_local_blob(roce_ctx_t* c, void* out, uint64_t bytes) {
    note("host blob %lu", bytes); return fails("host_blob") ? -1 : REAL(roce_local_blob)(c, out, bytes);
}
int roce_connect(roce_ctx_t* c, const void* blobs, uint64_t bytes) {
    note("host connect %lu", bytes); return fails("host_connect") ? -1 : REAL(roce_connect)(c, blobs, bytes);
}
int roce_start(roce_ctx_t* c) { note("host start"); return fails("host_start") ? -1 : REAL(roce_start)(c); }
int roce_host_op(roce_ctx_t* c, uint32_t seq, uint32_t raw, uint64_t timeout_us) {
    const uint64_t bytes = raw & 0x3FFFFFFFu;
    const uint8_t* out = g_outgoing + (seq & 1) * g_slot;
    uint64_t sum = kStart;
    if ((raw & SPARKNET_ROCE_MODE_EXCHANGE) == 0) sum = checksum(sum, out, bytes);
    else for (int rank = 0; rank < 4; ++rank) if (rank != g_rank)
        sum = checksum(sum, out + uint64_t(rank) * bytes, bytes);
    note("host op seq=%u raw=%x patience=%lu sum=%lx", seq, raw, timeout_us, sum);
    return fails("host_op") ? -1 : REAL(roce_host_op)(c, seq, raw, timeout_us);
}
int roce_failed(roce_ctx_t* c) { return REAL(roce_failed)(c); }
uint64_t roce_stat(roce_ctx_t* c, int which) { return REAL(roce_stat)(c, which); }
const char* roce_error(roce_ctx_t* c) { return REAL(roce_error)(c); }
// Only ds41-fast calls this, and `roce_host_op` does it too.
void roce_wake_all(void) { REAL(roce_wake_all)(); }
void roce_destroy(roce_ctx_t* c) { note("host destroy"); REAL(roce_destroy)(c); }

}
