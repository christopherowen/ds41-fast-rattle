// Runs PTX on the CPU, so that a kernel in Rust can be compared with the one in CUDA without a GPU. See README.md.
//
// A warp runs in lockstep, 32 lanes at once. Lanes that part run apart, the ones that are behind first, and meet
// again at the same instruction. Every access is checked for its bounds and alignment.
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cxxabi.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using i8 = int8_t; using i16 = int16_t; using i32 = int32_t; using i64 = int64_t; using u128 = unsigned __int128;
using std::string; using std::vector; using std::string_view;

[[noreturn]] static void fail(const string& s) { throw std::runtime_error(s); }

// ---------------------------------------------------------------- types
enum T : u8 { NONE, B8, B16, B32, B64, B128, U8, U16, U32, U64, S8, S16, S32, S64, F16, F32, F64, BF16, PRED,
              F16X2, BF16X2, F32X2, U16X2, S16X2, E4M3X2, E5M2X2, E2M1X2, E2M3X2, E3M2X2, UE8M0X2, E4M3, E2M1, UE8M0 };
static const std::unordered_map<string_view, T> TYPES = {
    {"b8", B8}, {"b16", B16}, {"b32", B32}, {"b64", B64}, {"b128", B128}, {"u8", U8}, {"u16", U16}, {"u32", U32}, {"u64", U64},
    {"s8", S8}, {"s16", S16}, {"s32", S32}, {"s64", S64}, {"f16", F16}, {"f32", F32}, {"f64", F64}, {"bf16", BF16}, {"pred", PRED},
    {"f16x2", F16X2}, {"bf16x2", BF16X2}, {"f32x2", F32X2}, {"u16x2", U16X2}, {"s16x2", S16X2}, {"e4m3x2", E4M3X2}, {"e5m2x2", E5M2X2},
    {"e2m1x2", E2M1X2}, {"e2m3x2", E2M3X2}, {"e3m2x2", E3M2X2}, {"ue8m0x2", UE8M0X2}, {"e4m3", E4M3}, {"e2m1", E2M1}, {"ue8m0", UE8M0}};
static int bytes_of(T t) {
    switch (t) {
        case B8: case U8: case S8: case E4M3: case E2M1: case UE8M0: case E2M1X2: return 1;
        case B16: case U16: case S16: case F16: case BF16: case E4M3X2: case E5M2X2: case E2M3X2: case E3M2X2: case UE8M0X2: return 2;
        case B64: case U64: case S64: case F64: case F32X2: return 8;
        case B128: return 16;
        case PRED: return 1;
        default: return 4;
    }
}
static bool is_signed(T t) { return t == S8 || t == S16 || t == S32 || t == S64; }
static bool is_float(T t) { return t == F16 || t == F32 || t == F64 || t == BF16; }

// ---------------------------------------------------------------- numbers
enum Rnd : u8 { RN, RZ, RM, RP };
static float f(u64 x) { return std::bit_cast<float>(u32(x)); }
static double g(u64 x) { return std::bit_cast<double>(x); }
static u64 of(float x) { return x != x ? 0x7FFFFFFFu : std::bit_cast<u32>(x); }
static u64 of(double x) { return x != x ? 0xFFF8000000000000ull : std::bit_cast<u64>(x); }
static float flush(float x) { return std::fabs(x) < 0x1p-126f ? std::copysign(0.0f, x) : x; }
struct Rounding {
    int old; bool on;
    explicit Rounding(Rnd r) : on(r != RN) {
        if (on) { old = fegetround(); fesetround(r == RZ ? FE_TOWARDZERO : r == RM ? FE_DOWNWARD : FE_UPWARD); }
    }
    ~Rounding() { if (on) fesetround(old); }
};
template <class V> [[gnu::noinline]] static V add_(V a, V b) { return a + b; }
template <class V> [[gnu::noinline]] static V sub_(V a, V b) { return a - b; }
template <class V> [[gnu::noinline]] static V mul_(V a, V b) { return a * b; }
template <class V> [[gnu::noinline]] static V div_(V a, V b) { return a / b; }
template <class V> [[gnu::noinline]] static V fma_(V a, V b, V c) { return std::fma(a, b, c); }
template <class V> [[gnu::noinline]] static V sqrt_(V a) { return std::sqrt(a); }
template <class To> [[gnu::noinline]] static To to_(double a) { return To(a); }
static double round_to_int(double x, Rnd r) {
    return r == RN ? std::nearbyint(x) : r == RZ ? std::trunc(x) : r == RM ? std::floor(x) : std::ceil(x);
}
// A float with E bits of exponent and M of mantissa. `inf` says that the format has infinities and NaNs as IEEE has.
static u32 encode(double v, int E, int M, Rnd r, bool finite, bool inf, u32 nan) {
    u32 sign = std::signbit(v) ? 1u << (E + M) : 0;
    int bias = (1 << (E - 1)) - 1; double a = std::fabs(v);
    u32 top = inf ? (((1u << E) - 1) << M) - 1 : (1u << (E + M)) - 1 - (E == 4 && M == 3 ? 1 : 0);  // the largest finite one
    if (v != v) return nan;
    auto over = [&]() -> u32 {
        if (finite) return sign | top;
        if (inf) return sign | (r == RZ || (r == RM && !sign) || (r == RP && sign) ? top : top + 1);
        return sign | (nan & ((1u << (E + M)) - 1));
    };
    if (std::isinf(v)) return over();
    if (a == 0) return sign;
    int e; std::frexp(a, &e); e = std::max(e - 1, 1 - bias);
    double q = std::ldexp(a, M - e);
    Rnd by = r == RM ? (sign ? RP : RZ) : r == RP ? (sign ? RZ : RP) : r;
    double n = round_to_int(q, by);
    u64 bits = u64(n) + (u64(e + bias - 1) << M);  // the hidden bit adds one to the exponent
    if (n == 0) return sign;
    return bits > top ? over() : sign | u32(bits);
}
static double decode(u32 x, int E, int M, bool inf) {
    u32 e = (x >> M) & ((1u << E) - 1), m = x & ((1u << M) - 1); int bias = (1 << (E - 1)) - 1;
    double s = (x >> (E + M)) & 1 ? -1.0 : 1.0;
    if (inf && e == (1u << E) - 1) return m ? NAN : s * INFINITY;
    if (E == 4 && M == 3 && !inf && e == 15 && m == 7) return NAN;
    return s * (e ? std::ldexp(double((1u << M) | m), int(e) - bias - M) : std::ldexp(double(m), 1 - bias - M));
}
static double small(T t, u32 x) {
    switch (t) {
        case F16: case F16X2: return decode(x & 0xFFFF, 5, 10, true);
        case BF16: case BF16X2: return decode(x & 0xFFFF, 8, 7, true);
        case E4M3: case E4M3X2: return decode(x & 0xFF, 4, 3, false);
        case E5M2X2: return decode(x & 0xFF, 5, 2, true);
        case E2M1: case E2M1X2: return decode(x & 0xF, 2, 1, false);
        case E2M3X2: return decode(x & 0x3F, 2, 3, false);
        case E3M2X2: return decode(x & 0x3F, 3, 2, false);
        case UE8M0: case UE8M0X2: return (x & 0xFF) == 255 ? NAN : std::ldexp(1.0, int(x & 0xFF) - 127);
        default: fail("no such small float");
    }
}
static u32 shrink(T t, double v, Rnd r, bool finite) {
    switch (t) {
        case F16: case F16X2: return encode(v, 5, 10, r, finite, true, 0x7FFF);
        case BF16: case BF16X2: return encode(v, 8, 7, r, finite, true, 0x7FFF);
        case E4M3: case E4M3X2: return encode(v, 4, 3, r, finite, false, 0x7F);
        case E5M2X2: return encode(v, 5, 2, r, finite, true, 0x7F);
        case E2M1: case E2M1X2: return encode(v, 2, 1, r, true, false, 0x7);
        case E2M3X2: return encode(v, 2, 3, r, true, false, 0x1F);
        case E3M2X2: return encode(v, 3, 2, r, true, false, 0x1F);
        case UE8M0: case UE8M0X2: {
            if (v != v || std::isinf(v)) return finite && v == v ? 254 : 255;
            double a = std::fabs(v); if (a == 0) return 0;
            int e; double m = std::frexp(a, &e); e -= 1; if (r == RP && m != 0.5) ++e;
            return u32(std::clamp(e + 127, 0, 254));
        }
        default: fail("no such small float");
    }
}
static int width(T t) { return t == F16X2 || t == BF16X2 || t == U16X2 || t == S16X2 ? 16 : t == E2M1X2 ? 4 : 8; }

// ---------------------------------------------------------------- instructions
enum Op : u8 {
    O_NOP, O_MOV, O_ADD, O_SUB, O_MUL, O_MULHI, O_MULWIDE, O_MAD, O_MADHI, O_MADWIDE, O_DIV, O_REM, O_NEG, O_ABS, O_MIN, O_MAX,
    O_AND, O_OR, O_XOR, O_NOT, O_CNOT, O_SHL, O_SHR, O_SHFL, O_SHFR, O_PRMT, O_BFE, O_BFI, O_BFIND, O_BREV, O_POPC, O_CLZ, O_LOP3, O_SAD,
    O_FMA, O_SQRT, O_RCP, O_RSQRT, O_EX2, O_LG2, O_SIN, O_COS, O_TANH, O_COPYSIGN, O_TESTP, O_CVT, O_SETP, O_SET, O_SELP, O_ISSPACE, O_DP4A, O_DP2A,
    O_CVTA_TO, O_CVTA_FROM, O_LD, O_ST, O_LDP, O_STP, O_ATOM, O_BRA, O_BRX, O_RET, O_TRAP, O_BAR, O_BARRED, O_WARPBAR, O_SHFLSYNC, O_VOTE, O_REDUX,
    O_ACTIVE, O_MATCH, O_MMA, O_WMMA, O_WMMALD, O_WMMAST, O_LDMATRIX, O_STMATRIX, O_CPASYNC, O_CPBULK, O_CPTENSOR, O_MBAR, O_CLOCK, O_YIELD, O_DISCARD, O_CPCOMMIT, O_CPWAIT, O_PREFETCH, O_CARRY, O_BEFORE, O_NEXT, O_FENCE };
enum Space : u8 { GENERIC, GLOBAL, SHARED, LOCAL, PARAM, CONSTANT };
enum Cmp : u8 { EQ, NE, LT, LE, GT, GE, EQU, NEU, LTU, LEU, GTU, GEU, NUM, NANS };
enum Rmw : u8 { A_ADD, A_MIN, A_MAX, A_AND, A_OR, A_XOR, A_EXCH, A_CAS, A_INC, A_DEC };
struct Ins {
    Op op = O_NOP; T t = NONE, t2 = NONE; Rnd rnd = RN; Space sp = GENERIC; u8 sub = 0, bop = 0; bool ftz = false, sat = false, integral = false, sync = false, soft = false, open = false, still = false;  // `still`: a load with .nc, see `changes`
    u8 sem = 0, reach = 0;  // 1 for an acquire, 2 for a release, 3 for both, 7 for a full fence, and whom they reach: 1 the block, 2 the cluster, 3 the GPU, 4 the system
    int keep = -1; struct Way { int keep = -1; u8 sign = 0; bool open = false, exact = false; int from = -1; } ways[2];  // for `fuse_pairs`
    u8 way = 0; size_t at = 0; std::atomic<u32> rounded{0};  // which product `px_ways` fuses this sum with, its place in the module's text, and how often fusing mattered
    int guard = -1; bool gneg = false; int dw = 4;
    vector<int> d, s;           // slots
    i64 off = 0; int target = -1; vector<int> targets; vector<int> extra;
    string text; int scope = 0; string label; std::atomic<u32> hits{0}; std::atomic<int> cache{0};
    Ins() = default;
    Ins(const Ins& o) { *this = o; }
    Ins& operator=(const Ins& o) {
        op = o.op; t = o.t; t2 = o.t2; rnd = o.rnd; sp = o.sp; sub = o.sub; bop = o.bop; ftz = o.ftz; sat = o.sat; integral = o.integral; sync = o.sync; soft = o.soft; open = o.open; still = o.still; sem = o.sem; reach = o.reach; keep = o.keep; ways[0] = o.ways[0]; ways[1] = o.ways[1];
        guard = o.guard; gneg = o.gneg; dw = o.dw; d = o.d; s = o.s; off = o.off; target = o.target; targets = o.targets; extra = o.extra; way = o.way; at = o.at;
        text = o.text; scope = o.scope; label = o.label; return *this;
    }
};
struct Var { u64 size = 0, align = 1; u64 at = 0; Space sp = GLOBAL; bool open = false; vector<u8> init; };
struct Slot { int at; T t; };
enum Special : int { TIDX, TIDY, TIDZ, NTIDX, NTIDY, NTIDZ, CTAX, CTAY, CTAZ, NCTAX, NCTAY, NCTAZ, LANEID, WARPID, NWARPID, LMEQ, LMLE, LMLT, LMGE, LMGT, SMEMDYN, SMEMTOT, SMID, GRIDID, SPECIALS };
static const std::unordered_map<string_view, int> SPECIAL = {
    {"%tid.x", TIDX}, {"%tid.y", TIDY}, {"%tid.z", TIDZ}, {"%ntid.x", NTIDX}, {"%ntid.y", NTIDY}, {"%ntid.z", NTIDZ}, {"%ctaid.x", CTAX}, {"%ctaid.y", CTAY},
    {"%ctaid.z", CTAZ}, {"%nctaid.x", NCTAX}, {"%nctaid.y", NCTAY}, {"%nctaid.z", NCTAZ}, {"%laneid", LANEID}, {"%warpid", WARPID}, {"%nwarpid", NWARPID},
    {"%lanemask_eq", LMEQ}, {"%lanemask_le", LMLE}, {"%lanemask_lt", LMLT}, {"%lanemask_ge", LMGE}, {"%lanemask_gt", LMGT},
    {"%dynamic_smem_size", SMEMDYN}, {"%total_smem_size", SMEMTOT}, {"%smid", SMID}, {"%gridid", GRIDID}};
struct Param { string name; u64 at, size, align; bool ptr; u64 ptr_align; };
struct Program {
    // Keep each lane's host base aligned for atomic accesses without expanding PTX bounds.
    u64 local_stride() const { return (local_bytes + 15) / 16 * 16; }
    string name; vector<Param> params; u64 param_bytes = 0; vector<Ins> code; int slots = SPECIALS; vector<std::pair<int, u64>> constants; struct Named { int at, n; u64 mask; }; vector<Named> registers;
    std::unordered_map<u64, int> pool; u64 local_bytes = 0, shared_bytes = 0, fine = 4; int reqntid[3] = {0, 0, 0};
    std::map<string, u64> shared_at;
};

constexpr u64 TAG_SHARED = 1ull << 56, TAG_LOCAL = 2ull << 56, TAG_PARAM = 3ull << 56, TAG_MASK = 0xFFull << 56;

static string_view trim(string_view s) {
    while (!s.empty() && isspace((unsigned char)s.front())) s.remove_prefix(1);
    while (!s.empty() && isspace((unsigned char)s.back())) s.remove_suffix(1);
    return s;
}
static vector<string_view> split(string_view s, char c) {
    vector<string_view> out; int depth = 0; size_t from = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || (s[i] == c && depth == 0)) { auto p = trim(s.substr(from, i - from)); if (!p.empty() || i < s.size()) out.push_back(p); from = i + 1; continue; }
        if (s[i] == '{' || s[i] == '[' || s[i] == '(') ++depth;
        if (s[i] == '}' || s[i] == ']' || s[i] == ')') --depth;
    }
    return out;
}
// The next place for something of this alignment. The unlucky one is a multiple of it, and of nothing larger.
static u64 aligned(u64 at, u64 align, bool unlucky) { at = (at + align - 1) / align * align; return unlucky && at / align % 2 == 0 ? at + align : at; }
static bool word(char c) { return isalnum((unsigned char)c) || c == '_' || c == '$' || c == '%'; }

struct Module {
    string text; std::unordered_map<string, size_t> entries, funcs; std::map<string, Var> vars; vector<string> names, pretty; std::map<std::pair<string, string>, u64> better;
    std::unordered_map<string, std::pair<size_t, size_t>> spans; size_t head = string::npos;  // where each kernel, function and variable is in the text, and where the first one starts
    std::map<string, std::unique_ptr<Program>> programs; std::mutex lock; bool unlucky = false; std::set<string> ticks;

    explicit Module(const string& path) {
        std::ifstream in(path, std::ios::binary); if (!in) fail("can't read " + path);
        std::stringstream ss; ss << in.rdbuf(); text = ss.str();
        // Module scope: entries, functions and variables. Bodies are only skipped here.
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t e = text.find('\n', i); if (e == string::npos) e = n;
            string_view l = trim(string_view(text).substr(i, e - i));
            size_t k;
            if (l.empty() || l.starts_with("//") || l[0] != '.') { i = e + 1; continue; }
            if ((k = l.find(".entry ")) != l.npos || (k = l.find(".func")) != l.npos) {
                bool entry = l.substr(k, 6) == ".entry";
                size_t p = i + (l.data() - (text.data() + i)) + k + (entry ? 7 : 5);
                size_t open = text.find_first_of("{;", p);  // a declaration ends with ;
                if (!entry) { p = text.find_first_not_of(" \t\n", p); if (text[p] == '(') p = text.find(')', p) + 1; p = text.find_first_not_of(" \t\n", p); }
                size_t q = p; while (q < n && word(text[q])) ++q;
                string name = text.substr(p, q - p); head = std::min(head, i);
                if (text[open] == '{') {
                    (entry ? entries : funcs)[name] = p; if (entry) names.push_back(name);
                    int depth = 0; size_t j = open;
                    for (; j < n; ++j) {
                        char c = text[j];
                        if (c == '/' && text[j + 1] == '/') { j = text.find('\n', j); continue; }
                        if (c == '"') { j = text.find('"', j + 1); continue; }
                        if (c == '{') ++depth; else if (c == '}' && --depth == 0) break;
                    }
                    spans[name] = {i, j + 1}; i = j + 1;
                } else i = open + 1;
                continue;
            }
            if (l.find(".shared") != l.npos || l.find(".global") != l.npos || l.find(".const") != l.npos) {
                size_t end = text.find(';', i), eq = std::min(end, text.find('=', i)); variable(string_view(text).substr(i, end - i), vars); head = std::min(head, i);
                for (size_t p = i; p < eq; ) { size_t q = p; while (q < eq && word(text[q])) ++q; if (q > p) { string name = text.substr(p, q - p); if (vars.count(name)) spans[name] = {i, end + 1}; } p = q + 1; }
                i = end + 1; continue;
            }
            i = e + 1;
        }
        for (auto& s : names) { int st; char* d = abi::__cxa_demangle(s.c_str(), nullptr, nullptr, &st); string it = st == 0 ? d : s; free(d); for (size_t at; (at = it.find("(anonymous namespace)::")) != it.npos;) it.erase(at, 23); pretty.push_back(it); }
    }
    // `.shared .align 4 .b8 name[16]` or several names, and perhaps `= {1, 2}`
    static void variable(string_view l, std::map<string, Var>& to, u64* local = nullptr, bool unlucky = false) {
        Var v; T t = B8; bool started = false; size_t i = 0;
        while (i < l.size()) {
            while (i < l.size() && (isspace((unsigned char)l[i]) || l[i] == ',')) ++i;
            if (i >= l.size()) break;
            if (l[i] == '.') {
                size_t j = i + 1; while (j < l.size() && (word(l[j]))) ++j;
                auto w = l.substr(i + 1, j - i - 1); i = j;
                if (w == "shared") v.sp = SHARED; else if (w == "global") v.sp = GLOBAL; else if (w == "const") v.sp = CONSTANT; else if (w == "local") v.sp = LOCAL;
                else if (w == "align") { v.align = strtoull(l.data() + i, nullptr, 10); while (i < l.size() && (isspace((unsigned char)l[i]) || isdigit((unsigned char)l[i]))) ++i; }
                else if (w == "attribute") { i = l.find(')', i) + 1; }
                else if (auto it = TYPES.find(w); it != TYPES.end()) { t = it->second; started = true; }
                continue;
            }
            if (!started) fail("a variable without a type: " + string(l.substr(0, 80)));
            size_t j = i; while (j < l.size() && word(l[j])) ++j;
            string name(l.substr(i, j - i)); u64 count = 1; Var x = v; x.align = std::max<u64>(v.align, bytes_of(t)); i = j;
            while (i < l.size() && l[i] == '[') { if (l[i + 1] == ']') { x.open = true; count = 0; } else count *= strtoull(l.data() + i + 1, nullptr, 10); i = l.find(']', i) + 1; }
            x.size = count * bytes_of(t); x.init.assign(x.size, 0);
            while (i < l.size() && isspace((unsigned char)l[i])) ++i;
            if (i < l.size() && l[i] == '=') {
                size_t at = 0; int depth = 0; ++i;
                for (; i < l.size(); ++i) {
                    if (l[i] == '{') { ++depth; continue; }
                    if (l[i] == '}') { if (--depth == 0) { ++i; break; } continue; }
                    if (l[i] == ',' || isspace((unsigned char)l[i])) { if (l[i] == ',' && depth == 0) break; continue; }
                    size_t q = i; while (q < l.size() && (word(l[q]) || l[q] == '-' || l[q] == '(' || l[q] == ')')) ++q;
                    u64 val = number(l.substr(i, q - i)); if (at + bytes_of(t) <= x.size) memcpy(&x.init[at], &val, std::min(8, bytes_of(t))); at += bytes_of(t); i = q - 1;
                }
            }
            if (local) { x.at = *local = aligned(*local, x.align, unlucky); *local += x.size; }
            to[name] = x;
        }
    }
    static u64 number(string_view s) {
        bool neg = false; if (!s.empty() && s[0] == '-') { neg = true; s.remove_prefix(1); }
        u64 v = 0;
        if (s.starts_with("0f") || s.starts_with("0F")) v = strtoull(string(s.substr(2)).c_str(), nullptr, 16);
        else if (s.starts_with("0d") || s.starts_with("0D")) v = strtoull(string(s.substr(2)).c_str(), nullptr, 16);
        else if (s.find('.') != s.npos) v = std::bit_cast<u32>(strtof(string(s).c_str(), nullptr));
        else if (s.starts_with("0b")) v = strtoull(string(s.substr(2)).c_str(), nullptr, 2);
        else v = strtoull(string(s).c_str(), nullptr, 0);
        return neg ? 0 - v : v;
    }
    string find(const string& want) const {
        // By name, by `name<args>`, or by the whole mangled name.
        vector<string> hits; string plain, args; size_t lt = want.find('<'); plain = want.substr(0, lt); if (lt != string::npos) args = want.substr(lt);
        // Without spaces, the `u` of a number and the type of an enum's value: `<224u, (Layout)2>` is also `<224, 2>`.
        auto squeeze = [](const string& s) {
            string to;
            for (size_t i = 0; i < s.size(); ++i) {
                char before = to.empty() ? 0 : to.back(), after = i + 1 < s.size() ? s[i + 1] : 0;
                if (s[i] == ' ' || s[i] == 'u' && isdigit(before) && (after == ',' || after == '>')) continue;
                if (s[i] == '(' && (before == ',' || before == '<')) { i = std::min(s.find(')', i), s.size()); continue; }
                to += s[i];
            }
            return to;
        };
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == want) return want;
            string_view p = pretty[i]; size_t at = 0; bool hit = false;
            while ((at = p.find(plain, at)) != p.npos) {
                bool left = at == 0 || !word(p[at - 1]); size_t e = at + plain.size(); bool right = e == p.size() || !word(p[e]);
                if (left && right) { hit = args.empty() || squeeze(string(p.substr(e))).starts_with(squeeze(args)); if (hit) break; }
                at = e;
            }
            if (hit) hits.push_back(names[i]);
        }
        if (hits.size() == 1) return hits[0];
        string all; for (size_t i = 0; i < names.size(); ++i) if (std::find(hits.begin(), hits.end(), names[i]) != hits.end()) all += "\n  " + pretty[i].substr(0, 200);
        fail((hits.empty() ? "no kernel " : "more than one kernel ") + want + all);
    }
    Program& program(const string& name);
    // A part of the text with each statement on a line of its own, so that a line says which one it is.
    string spread(size_t a, size_t z) const {
        string out; bool comment = false;
        for (size_t k = a; k < z; ++k) { out += text[k]; if (text[k] == '\n') comment = false; else if (text[k] == '/' && k + 1 < z && text[k + 1] == '/') comment = true; else if (text[k] == ';' && !comment && k + 1 < text.size() && text[k + 1] != '\n') out += '\n'; }
        return out;
    }
    // What a file needs to have this kernel alone: the parts of the text, in their order.
    vector<std::pair<size_t, size_t>> parts(const string& name) const {
        std::set<std::pair<size_t, size_t>> all; vector<std::pair<size_t, size_t>> left{spans.at(name)};
        while (!left.empty()) {
            auto it = left.back(); left.pop_back(); if (!all.insert(it).second) continue;
            for (size_t p = it.first; p < it.second; ) { size_t q = p; while (q < it.second && word(text[q])) ++q; if (q - p > 3) if (auto x = spans.find(text.substr(p, q - p)); x != spans.end() && !entries.count(x->first)) left.push_back(x->second); p = q + 1; }
        }
        all.erase(spans.at(name)); vector<std::pair<size_t, size_t>> out(all.begin(), all.end()); out.push_back(spans.at(name)); return out;
    }
};

struct Compiler {
    Module& m; Program& p;
    struct Scope { int parent; std::unordered_map<string, Slot> names; std::unordered_map<string, std::pair<int, T>> many; std::map<string, Var> vars; std::unordered_map<string, int> labels; std::unordered_map<string, vector<string>> tables; };
    vector<Scope> scopes; vector<int> stack;
    Compiler(Module& m, Program& p) : m(m), p(p) {}

    int fresh(T t) { int at = p.slots; p.slots += t == B128 ? 2 : 1; return at; }
    int constant(u64 v) {
        auto it = p.pool.find(v); if (it != p.pool.end()) return it->second;
        int at = p.slots++; p.pool[v] = at; p.constants.push_back({at, v}); return at;
    }
    const Slot* reg(string_view name, Slot& tmp) {
        string n(name);
        for (int s = stack.back(); s >= 0; s = scopes[s].parent) {
            auto it = scopes[s].names.find(n); if (it != scopes[s].names.end()) return &it->second;
            size_t k = n.size(); while (k > 0 && isdigit((unsigned char)n[k - 1])) --k;
            if (k < n.size()) { auto j = scopes[s].many.find(n.substr(0, k)); if (j != scopes[s].many.end()) { int w = j->second.second == B128 ? 2 : 1; tmp = {j->second.first + w * atoi(n.c_str() + k), j->second.second}; return &tmp; } }
        }
        return nullptr;
    }
    const Var* var(string_view name) {
        string n(name);
        for (int s = stack.back(); s >= 0; s = scopes[s].parent) { auto it = scopes[s].vars.find(n); if (it != scopes[s].vars.end()) return &it->second; }
        auto it = m.vars.find(n); return it == m.vars.end() ? nullptr : &it->second;
    }
    // Where a variable is. Those of the module get their place in shared memory when a kernel first names them.
    u64 place(const string& name, const Var& v) {
        if (v.sp == LOCAL) return v.at;
        if (v.sp != SHARED) return u64(reinterpret_cast<uintptr_t>(v.init.data()));
        auto it = p.shared_at.find(name); if (it != p.shared_at.end()) return it->second;
        if (v.open) { open_align = std::max(open_align, v.align); return p.shared_at[name] = ~0ull; }  // after all others, see finish
        u64 align = v.align;
        for (auto& [of, n] : m.better) if (of.first == p.name && name.ends_with(of.second)) align = n;
        if (m.unlucky) p.fine = std::min(p.fine, align);  // arrays may begin in the middle of a word now
        u64 at = aligned(p.shared_bytes, align, m.unlucky); p.shared_bytes = at + v.size; return p.shared_at[name] = at;
    }
    u64 open_align = 1; int clocks = 0;
    vector<int> open_uses;  // constants that wait for the place of dynamic shared memory
    int symbol(string_view s, T* type = nullptr) {
        i64 plus = 0; size_t k = s.find('+'); string_view name = s;
        if (k != s.npos) { name = trim(s.substr(0, k)); plus = i64(number(trim(s.substr(k + 1)))); }
        if (auto it = param_place.find(string(name)); it != param_place.end() && !local_param(string(name))) return constant((TAG_PARAM | it->second) + plus);
        const Var* v = var(name); if (!v) fail("unknown name " + string(s));
        u64 at = place(string(name), *v); if (type) *type = B64;
        if (at == ~0ull) { int c = p.slots++; p.constants.push_back({c, u64(plus)}); open_uses.push_back(int(p.constants.size()) - 1); return c; }
        return constant(at + plus);
    }
    static u64 number(string_view s) { return Module::number(s); }
    // A source operand. Sets the type of a register.
    int source(string_view s, T* type = nullptr) {
        s = trim(s); if (s.empty()) fail("an empty operand");
        if (s[0] == '!' ) { int a = source(s.substr(1)); int d = fresh(PRED); Ins n; n.op = O_NOT; n.t = PRED; n.d = {d}; n.s = {a}; n.text = "!"; emit(n); return d; }
        if (s[0] == '-' && s.size() > 1 && !isdigit((unsigned char)s[1])) { T t = B32; int a = source(s.substr(1), &t); int d = fresh(t); Ins n; n.op = O_NEG; n.t = F32; n.d = {d}; n.s = {a}; n.text = "-"; emit(n); return d; }
        if (isdigit((unsigned char)s[0]) || s[0] == '-') { while (!s.empty() && s.back() == 'U') s.remove_suffix(1); return constant(number(s)); }
        // Of the kernels in `ticks`, each read of the clock but the first in the text comes 1000 cycles after that one.
        if (s == "%clock" || s == "%clock64" || s == "%globaltimer") return constant(m.ticks.count(p.name) && clocks++ ? 1000 : 0);
        auto it = SPECIAL.find(s); if (it != SPECIAL.end()) { if (type) *type = B32; return it->second; }
        Slot tmp; if (auto* r = reg(s, tmp)) { if (type) *type = r->t; return r->at; }
        return symbol(s, type);
    }
    int dest(string_view s, T* type = nullptr) {
        s = trim(s); if (s == "_") return fresh(B64);
        Slot tmp; if (auto* r = reg(s, tmp)) { if (type) *type = r->t; return r->at; }
        fail("unknown register " + string(s));
    }
    vector<string_view> group(string_view s) { s = trim(s); if (!s.empty() && s[0] == '{') return split(s.substr(1, s.rfind('}') - 1), ','); return {s}; }
    // An address: a register or a name, and an offset.
    int address(string_view s, i64& off, Space) {
        s = trim(s); if (s.empty() || s[0] != '[') fail("not an address: " + string(s)); s = trim(s.substr(1, s.rfind(']') - 1));
        size_t k = s.find('+'); off = 0; string_view base = s;
        if (k != s.npos) { base = trim(s.substr(0, k)); off = i64(number(trim(s.substr(k + 1)))); }
        else if (size_t q = s.find('-', 1); q != s.npos) { base = trim(s.substr(0, q)); off = -i64(number(trim(s.substr(q + 1)))); }
        if (isdigit((unsigned char)base[0])) return constant(number(base));
        Slot tmp; if (auto* r = reg(base, tmp)) return r->at;
        return symbol(base);
    }
    size_t now = 0;  // where the statement is
    void emit(const Ins& i) { p.code.push_back(i); p.code.back().at = now; p.code.back().scope = stack.empty() ? 0 : stack.back(); }

    // The parameters in ( ), from i on. Returns their names, sizes and places.
    static vector<Param> signature(string_view s) {
        vector<Param> out; u64 at = 0;
        for (auto part : split(s, ',')) {
            Param q{"", 0, 0, 1, false, 0}; T t = B8; u64 count = 1; size_t i = 0; bool after_ptr = false;
            while (i < part.size()) {
                if (isspace((unsigned char)part[i])) { ++i; continue; }
                if (part.substr(i, 2) == "//") { i = part.find('\n', i); if (i == part.npos) break; continue; }
                size_t j = i + 1; while (j < part.size() && word(part[j])) ++j;
                auto w = part.substr(i, j - i); i = j;
                if (w == ".ptr") q.ptr = after_ptr = true;
                else if (w == ".align") { u64 a = strtoull(part.data() + i, nullptr, 10); while (i < part.size() && (isspace((unsigned char)part[i]) || isdigit((unsigned char)part[i]))) ++i; (after_ptr ? q.ptr_align : q.align) = a; }
                else if (w[0] == '.') { if (auto it = TYPES.find(w.substr(1)); it != TYPES.end()) t = it->second; }
                else { q.name = string(w); if (i < part.size() && part[i] == '[') { count = strtoull(part.data() + i + 1, nullptr, 10); i = part.find(']', i) + 1; } }
            }
            if (q.name.empty()) continue;
            q.size = count * bytes_of(t); q.align = std::max<u64>(q.align, bytes_of(t)); at = (at + q.align - 1) / q.align * q.align; q.at = at; at += q.size; out.push_back(q);
        }
        return out;
    }
    std::unordered_map<string, u64> param_place;           // of the kernel
    void entry(const string& name) {
        size_t i = m.entries.at(name) + name.size(); size_t open = m.text.find('(', i), close = m.text.find(')', open);
        size_t body = m.text.find('{', i);
        if (open < body) { p.params = signature(string_view(m.text).substr(open + 1, close - open - 1)); for (auto& q : p.params) { param_place[q.name] = q.at; p.param_bytes = std::max(p.param_bytes, q.at + q.size); } }
        size_t rq = m.text.find(".reqntid", i);
        if (rq < body) { const char* c = m.text.c_str() + rq + 8; for (int k = 0; k < 3; ++k) { char* e; p.reqntid[k] = int(strtol(c, &e, 10)); c = e; while (*c == ',' || *c == ' ') ++c; } }
        scopes.push_back({-1, {}, {}, {}, {}, {}}); stack = {0};
        block(body);
        finish();
    }
    int depth_calls = 0;
    // Reads the block that opens at `i`, whose outermost braces share the scope that is there.
    size_t block(size_t i) {
        const string& s = m.text; int base = int(stack.size()); bool first = true;
        for (;;) {
            while (isspace((unsigned char)s[i])) ++i;
            if (s[i] == '/' && s[i + 1] == '/') { i = s.find('\n', i) + 1; continue; }
            if (s[i] == '/' && s[i + 1] == '*') { i = s.find("*/", i) + 2; continue; }
            if (s[i] == ';') { ++i; continue; }
            if (s[i] == '#') { i = s.find('\n', i) + 1; continue; }
            if (s[i] == '{') { if (first) stack.push_back(stack.back()); else { scopes.push_back({stack.back(), {}, {}, {}, {}, {}}); stack.push_back(int(scopes.size()) - 1); } first = false; ++i; continue; }
            if (s[i] == '}') { stack.pop_back(); ++i; if (int(stack.size()) == base) return i; continue; }
            if (s[i] == '.') {
                size_t j = i + 1; while (word(s[j])) ++j; string_view w = string_view(s).substr(i, j - i);
                if (w == ".loc" || w == ".file") { i = s.find('\n', i) + 1; continue; }
                size_t e = s.find(';', i); string_view all = string_view(s).substr(j, e - j);
                if (w == ".reg") registers(all);
                else if (w == ".local") Module::variable(string_view(s).substr(i, e - i), scopes[stack.back()].vars, &p.local_bytes, m.unlucky);
                else if (w == ".shared") {  // in the order of the declarations: PTX leaves it open, and some kernels need more than the alignment that they ask for
                    std::map<string, Var> these; Module::variable(string_view(s).substr(i, e - i), these);
                    for (auto& [n, v] : these) { auto& kept = scopes[stack.back()].vars[n] = v; if (!kept.open) place(n, kept); }
                }
                else if (w == ".param") { for (auto& q : signature(string_view(s).substr(i, e - i))) { Var v; v.sp = LOCAL; v.size = q.size; v.align = q.align; p.local_bytes = (p.local_bytes + 15) / 16 * 16; v.at = p.local_bytes; p.local_bytes += q.size; scopes[stack.back()].vars[q.name] = v; } }
                else if (w == ".pragma" || w == ".noreturn") {}
                else fail("unknown directive " + string(w));
                i = e + 1; continue;
            }
            size_t j = i; while (word(s[j])) ++j;
            if (j > i && s[j] == ':' && s[j + 1] != ':') {
                string label = s.substr(i, j - i); i = j + 1; size_t k = i; while (isspace((unsigned char)s[k])) ++k;
                if (s.compare(k, 14, ".branchtargets") == 0) { size_t e = s.find(';', k); vector<string> t; for (auto x : split(string_view(s).substr(k + 14, e - k - 14), ',')) t.push_back(string(x)); scopes[stack.back()].tables[label] = t; i = e + 1; }
                else if (s.compare(k, 9, ".callprot") == 0) i = s.find(';', k) + 1;
                else scopes[stack.back()].labels[label] = int(p.code.size());
                continue;
            }
            size_t e = s.find(';', i); string_view st = trim(string_view(s).substr(i, e - i)); now = i;
            try { statement(st); } catch (std::exception& x) { fail(string(x.what()) + " in `" + string(st.substr(0, 200)) + "`"); }
            i = e + 1;
        }
    }
    static u64 all_of(T t) { return t == PRED ? 1 : t == B128 || t == U64 || t == S64 || t == F64 || t == B64 ? ~0ull : t == B16 || t == U16 || t == S16 || t == F16 || t == BF16 ? 0xFFFFull : t == B8 || t == U8 || t == S8 ? 0xFFull : 0xFFFFFFFFull; }
    void registers(string_view s) {
        s = trim(s); size_t j = 1; while (word(s[j])) ++j; auto it = TYPES.find(s.substr(1, j - 1)); if (it == TYPES.end()) fail("unknown type " + string(s));
        T t = it->second; int w = t == B128 ? 2 : 1;
        for (auto n : split(s.substr(j), ',')) {
            size_t k = n.find('<');
            if (k != n.npos) { int c = atoi(string(n.substr(k + 1)).c_str()); p.registers.push_back({p.slots, w * (c + 1), all_of(t)}); scopes[stack.back()].many[string(n.substr(0, k))] = {p.slots, t}; p.slots += w * (c + 1); }
            else { p.registers.push_back({p.slots, w, all_of(t)}); scopes[stack.back()].names[string(n)] = {p.slots, t}; p.slots += w; }
        }
    }
    void finish() {
        for (auto& i : p.code) {
            auto look = [&](const string& l) { for (int s = i.scope; s >= 0; s = scopes[s].parent) { auto it = scopes[s].labels.find(l); if (it != scopes[s].labels.end()) return it->second; } fail("unknown label " + l); };
            if (i.op == O_BRA) i.target = i.target < -1 ? ends.at(i.target) : look(i.label);
            if (i.op == O_BRX) { for (int s = i.scope; s >= 0; s = scopes[s].parent) { auto it = scopes[s].tables.find(i.label); if (it != scopes[s].tables.end()) { for (auto& l : it->second) i.targets.push_back(look(l)); break; } } if (i.targets.empty()) fail("no table " + i.label); }
        }
        p.shared_bytes = m.unlucky && open_align > 1 ? aligned(p.shared_bytes, open_align, true) : (p.shared_bytes + 15) / 16 * 16;
        for (int c : open_uses) p.constants[c].second += p.shared_bytes;
    }
    std::map<int, int> ends; int next_end = -2;

    void call(string_view rest) {
        // call.uni (retval0), name, (param0, param1)
        auto o = split(rest, ','); string_view rets = "", args = ""; string name;
        for (auto x : o) { if (x[0] == '(') { if (name.empty()) rets = x; else args = x; } else if (name.empty()) name = string(x); }
        auto inner = [](string_view x) { return x.empty() ? vector<string_view>{} : split(x.substr(1, x.size() - 2), ','); };
        if (name == "__assertfail" || name == "abort") { Ins t; t.op = O_TRAP; t.text = "assertion"; emit(t); return; }
        if (name == "vprintf") return;
        auto it = m.funcs.find(name); if (it == m.funcs.end()) fail("no function " + name);
        if (++depth_calls > 40) fail("recursion");
        const string& s = m.text; size_t q = it->second, start = q; vector<Param> outs, ins;
        size_t line = s.rfind(".func", q); size_t r = s.find('(', line); if (r < start) outs = signature(string_view(s).substr(r + 1, s.find(')', r) - r - 1));
        size_t open = s.find('(', start), body = s.find('{', start); if (open < body) ins = signature(string_view(s).substr(open + 1, s.find(')', open) - open - 1));
        // Its parameters are the caller's variables, by another name.
        std::map<string, Var> bound; auto a = inner(args), b = inner(rets);
        for (size_t k = 0; k < ins.size(); ++k) bound[ins[k].name] = *var(a[k]);
        for (size_t k = 0; k < outs.size(); ++k) bound[outs[k].name] = *var(b[k]);
        int mark = next_end--, keep_ret = current_ret; auto keep = stack; scopes.push_back({-1, {}, {}, bound, {}, {}}); stack = {int(scopes.size()) - 1};
        current_ret = mark; block(body); current_ret = keep_ret; stack = keep; ends[mark] = int(p.code.size()); --depth_calls;
        Ins n; n.op = O_NOP; n.text = "return"; emit(n);
    }
    int current_ret = -1;

    void statement(string_view st) {
        Ins I; I.text = string(st);
        if (st[0] == '@') { st.remove_prefix(1); if (st[0] == '!') { I.gneg = true; st.remove_prefix(1); } size_t j = 0; while (j < st.size() && word(st[j])) ++j; I.guard = source(st.substr(0, j)); st = trim(st.substr(j)); }
        size_t j = 0; while (j < st.size() && !isspace((unsigned char)st[j])) ++j;
        string_view opc = st.substr(0, j), rest = trim(st.substr(j)); auto w = split(opc, '.'); auto o = split(rest, ',');
        while (!w.empty() && w.back().empty()) w.pop_back();
        string_view k = w[0]; auto has = [&](string_view x) { return std::find(w.begin(), w.end(), x) != w.end(); };
        vector<T> ts; for (size_t q = 1; q < w.size(); ++q) if (auto it = TYPES.find(w[q]); it != TYPES.end()) ts.push_back(it->second);
        I.t = ts.empty() ? NONE : ts.back(); I.ftz = has("ftz"); I.sat = has("sat"); I.integral = has("rni") || has("rzi") || has("rmi") || has("rpi");
        for (auto x : w) { if (x == "rz" || x == "rzi") I.rnd = RZ; if (x == "rm" || x == "rmi") I.rnd = RM; if (x == "rp" || x == "rpi") I.rnd = RP; }
        I.soft = has("volatile") || has("relaxed") || has("acquire") || has("release") || has("seq_cst") || k == "atom" || k == "red" || k == "mbarrier";
        I.still = k == "ld" && has("nc"); I.sem = has("acquire") ? 1 : has("release") ? 2 : has("acq_rel") || has("sc") ? 3 : 0;
        I.reach = has("cta") || has("shared") || has("shared::cta") ? 1 : has("cluster") ? 2 : has("sys") || has("volatile") ? 4 : 3;
        for (auto x : w) { if (x == "global") I.sp = GLOBAL; else if (x == "shared" || x == "shared::cta") I.sp = SHARED; else if (x == "local") I.sp = LOCAL; else if (x == "param") I.sp = PARAM; else if (x == "const") I.sp = CONSTANT; }
        T dt = NONE;
        auto simple = [&](Op op, size_t from = 1) {
            I.op = op; auto ds = split(o[0], '|'); for (auto x : ds) I.d.push_back(dest(x, dt == NONE ? &dt : nullptr));
            for (size_t q = from; q < o.size(); ++q) I.s.push_back(source(o[q])); I.dw = dt == PRED ? 1 : bytes_of(dt); emit(I);
        };
        if (k == "mov") {
            if (o[1][0] == '{' || o[0][0] == '{') {  // packs or unpacks
                I.op = O_MOV; I.sub = 1; for (auto x : group(o[0])) I.d.push_back(dest(x, &dt)); T st2 = NONE; for (auto x : group(o[1])) I.s.push_back(source(x, &st2)); I.dw = bytes_of(dt);
                I.extra = {bytes_of(st2 == NONE ? B32 : st2)}; if (I.t == B128 && I.s.size() == 1) I.sub = 2; else if (I.t == B128) I.sub = 3; emit(I); return; }
            return simple(O_MOV);
        }
        if (k == "addc" || k == "madc" || ((k == "add" || k == "mad") && has("cc"))) {  // sums of more than one word: the carry goes from one to the next
            if (has("wide") || is_float(I.t)) fail("carry"); I.sub = k[0] == 'a' ? 0 : has("hi") ? 2 : 1; I.bop = (k.back() == 'c') | (has("cc") << 1); return simple(O_CARRY); }
        if (k == "subc" || (k == "sub" && has("cc"))) fail("borrow");
        I.open = (I.t == F32 || I.t == F64 || I.t == F32X2) && !has("rn") && !has("rz") && !has("rm") && !has("rp") && !I.sat;
        // In add.rn.f32.f16 only the first operand is half precision, and in fma.rn.f32.f16 the two factors are. They become
        // f32 first. What they are added to and the result are f32.
        static const std::set<string_view> sums = {"add", "sub", "mul", "mul24", "mad", "fma", "div", "rem", "neg", "abs", "min", "max"};
        if (ts.size() > 1 && sums.count(k)) {
            if (opc != "add.rn.f32.f16" && opc != "fma.rn.f32.f16") fail("mixed types");
            I.t = F32; I.t2 = F16;
        }
        if (k == "add") return simple(O_ADD); if (k == "sub") return simple(O_SUB);
        if (k == "mul") return simple(has("wide") ? O_MULWIDE : has("hi") ? O_MULHI : O_MUL);
        if (k == "mad") return simple(has("wide") ? O_MADWIDE : has("hi") ? O_MADHI : is_float(I.t) ? O_FMA : O_MAD);
        if (k == "mul24") return simple(O_MUL); if (k == "fma") return simple(O_FMA); if (k == "div") return simple(O_DIV); if (k == "rem") return simple(O_REM);
        if (k == "neg") return simple(O_NEG); if (k == "abs") return simple(O_ABS);
        if (k == "min" || k == "max") {
            if (o.size() != 3 && !(o.size() == 4 && I.t == F32 && w.size() == (has("ftz") ? 3u : 2u)))
                fail("min/max operands or modifiers");
            I.sub = k == "max" && has("relu"); return simple(k == "min" ? O_MIN : O_MAX);
        }
        if (k == "and") return simple(O_AND); if (k == "or") return simple(O_OR); if (k == "xor") return simple(O_XOR); if (k == "not") return simple(O_NOT); if (k == "cnot") return simple(O_CNOT);
        if (k == "shl") return simple(O_SHL); if (k == "shr") return simple(O_SHR);
        if (k == "shf") { I.sub = has("wrap"); return simple(has("l") ? O_SHFL : O_SHFR); }
        if (k == "prmt") return simple(O_PRMT); if (k == "bfe") return simple(O_BFE); if (k == "bfi") return simple(O_BFI);
        if (k == "bfind") { I.sub = has("shiftamt"); return simple(O_BFIND); }
        if (k == "brev") return simple(O_BREV); if (k == "popc") return simple(O_POPC); if (k == "clz") return simple(O_CLZ); if (k == "lop3") return simple(O_LOP3); if (k == "sad") return simple(O_SAD);
        if (k == "sqrt") return simple(O_SQRT); if (k == "rcp") { I.sub = has("approx"); return simple(O_RCP); } if (k == "rsqrt") { I.sub = has("approx"); return simple(O_RSQRT); }
        if (k == "ex2") return simple(O_EX2); if (k == "lg2") return simple(O_LG2); if (k == "sin") return simple(O_SIN); if (k == "cos") return simple(O_COS); if (k == "tanh") return simple(O_TANH);
        if (k == "copysign") return simple(O_COPYSIGN); if (k == "dp4a") { I.t2 = ts[0]; return simple(O_DP4A); }
        if (k == "testp") { static const char* N[] = {"finite", "infinite", "number", "notanumber", "normal", "subnormal"}; for (int q = 0; q < 6; ++q) if (has(N[q])) I.sub = q; return simple(O_TESTP); }
        if (k == "isspacep") { if (I.sp == GENERIC || I.sp == CONSTANT) fail("isspacep"); return simple(O_ISSPACE); }
        if (k == "cvt") { if (ts.size() < 2) fail("cvt"); I.t = ts[ts.size() - 2]; I.t2 = ts.back(); I.sub = has("satfinite") ? 1 : 0; I.bop = has("scaled::n2::ue8m0"); return simple(O_CVT); }
        if (k == "setp" || k == "set") {
            static const std::unordered_map<string_view, int> C = {{"eq", EQ}, {"ne", NE}, {"lt", LT}, {"le", LE}, {"gt", GT}, {"ge", GE}, {"lo", LT}, {"ls", LE}, {"hi", GT}, {"hs", GE}, {"equ", EQU}, {"neu", NEU}, {"ltu", LTU}, {"leu", LEU}, {"gtu", GTU}, {"geu", GEU}, {"num", NUM}, {"nan", NANS}};
            I.sub = C.at(w[1]); I.bop = has("and") ? 1 : has("or") ? 2 : has("xor") ? 3 : 0; I.t2 = k == "set" ? ts[0] : NONE; return simple(k == "set" ? O_SET : O_SETP);
        }
        if (k == "selp") return simple(O_SELP); 
        if (k == "cvta") { bool to = has("to"); return simple(to ? O_CVTA_TO : O_CVTA_FROM); }
        if (k == "ld" || k == "st") {
            int v = has("v2") ? 2 : has("v4") ? 4 : has("v8") ? 8 : 1; bool ld = k == "ld"; I.op = ld ? O_LD : O_ST; auto regs = group(o[ld ? 0 : 1]); auto addr = o[ld ? 1 : 0]; (void)v;
            for (auto x : regs) { if (ld) I.d.push_back(dest(x, &dt)); else if (trim(x) == "_") { I.bop |= 1 << I.s.size(); I.s.push_back(constant(0)); } else I.s.push_back(source(x, &dt)); } I.dw = bytes_of(dt);
            if (I.bop && I.sp != GLOBAL) fail("a store with a gap, not to global memory");
            if (I.sp == PARAM) {
                string_view a = trim(addr.substr(1, addr.rfind(']') - 1)); size_t q = a.find('+'); string n(trim(a.substr(0, q))); i64 off = q == a.npos ? 0 : i64(number(trim(a.substr(q + 1))));
                Slot tmp; if (auto* r = reg(n, tmp)) { I.extra = {r->at}; I.off = off; I.sp = GENERIC; emit(I); return; }
                if (auto* x = local_param(n)) { I.sp = LOCAL; I.extra = {constant(x->at)}; I.off = off; emit(I); return; }
                I.op = O_LDP; I.off = i64(param_place.at(n)) + off; emit(I); return;
            }
            I.extra = {address(addr, I.off, I.sp)}; emit(I); return;
        }
        if (k == "atom" || k == "red") {
            static const std::unordered_map<string_view, int> A = {{"add", A_ADD}, {"min", A_MIN}, {"max", A_MAX}, {"and", A_AND}, {"or", A_OR}, {"xor", A_XOR}, {"exch", A_EXCH}, {"cas", A_CAS}, {"inc", A_INC}, {"dec", A_DEC}};
            I.op = O_ATOM; bool found = false; for (auto x : w) if (auto it = A.find(x); it != A.end()) { I.sub = it->second; found = true; } if (!found) fail("which atomic?");
            size_t q = 0; if (k == "atom") I.d.push_back(dest(o[q++], &dt)); I.extra = {address(o[q++], I.off, I.sp)}; for (; q < o.size(); ++q) I.s.push_back(source(o[q])); I.dw = dt == NONE ? 8 : bytes_of(dt); emit(I); return;
        }
        if (k == "bra") { I.op = O_BRA; I.label = string(o[0]); emit(I); return; }
        if (k == "brx") { I.op = O_BRX; I.s = {source(o[0])}; I.label = string(o[1]); emit(I); return; }
        if (k == "ret" || k == "exit") { if (current_ret < -1 && k == "ret") { I.op = O_BRA; I.target = current_ret; I.label = "?"; } else I.op = O_RET; emit(I); return; }
        if (k == "trap") { I.op = O_TRAP; emit(I); return; }
        if (k == "call") { call(rest); return; }
        if (k == "bar" || k == "barrier") {
            if (has("warp")) { I.op = O_WARPBAR; I.sync = true; I.s = {source(o[0])}; emit(I); return; }
            if (has("red")) { I.op = O_BARRED; I.sub = has("and") ? 0 : has("or") ? 1 : 2; I.d = {dest(o[0])}; string_view last = o.back(); I.s = {source(last)}; if (o.size() > 3) I.extra = {source(o[2])}; I.off = i64(number(o[1])); emit(I); return; }
            I.op = O_BAR; I.s = {source(o[0])}; if (o.size() > 1) I.s.push_back(source(o[1])); emit(I); return;
        }
        if (k == "shfl") { I.sync = has("sync"); I.sub = has("up") ? 0 : has("down") ? 1 : has("bfly") ? 2 : 3; return simple(O_SHFLSYNC); }
        if (k == "vote") { I.sync = true; I.sub = has("all") ? 0 : has("any") ? 1 : has("uni") ? 2 : 3; return simple(O_VOTE); }
        if (k == "redux") { static const char* N[] = {"add", "min", "max", "and", "or", "xor"}; for (int q = 0; q < 6; ++q) if (has(N[q])) I.sub = q; I.sync = true; return simple(O_REDUX); }
        if (k == "activemask") return simple(O_ACTIVE);
        if (k == "match") { I.sync = true; I.sub = has("all"); return simple(O_MATCH); }
        if (k == "mma") {
            I.op = O_MMA; I.sync = true; int shape = 0; for (auto x : w) if (x[0] == 'm' && x.size() > 4 && isdigit((unsigned char)x[1])) { int a, b, c; if (sscanf(string(x).c_str(), "m%dn%dk%d", &a, &b, &c) == 3) { shape = c; if (a != 16 || b != 8) fail("mma shape"); } }
            I.off = shape; T ta = NONE; for (size_t q = 0; q < ts.size(); ++q) if (q == 1) ta = ts[q]; I.t = ts[0]; I.t2 = ta; T tb = ts[2]; I.bop = tb; bool scaled = has("block_scale"); I.sat = has("scale_vec::2X");
            for (auto x : group(o[0])) I.d.push_back(dest(x)); for (int q = 1; q <= 3; ++q) for (auto x : group(o[q])) I.s.push_back(source(x)); I.sub = u8(group(o[1]).size() * 16 + group(o[2]).size());
            if (scaled) { I.extra = {source(o[4]), source(o[6])}; for (auto x : group(o[5])) I.extra.push_back(source(x)); for (auto x : group(o[7])) I.extra.push_back(source(x)); }
            emit(I); return;
        }
        if (k == "wmma") {
            I.sync = true;
            if (w[1] == "mma") { I.op = O_WMMA; for (auto x : group(o[0])) I.d.push_back(dest(x)); for (size_t q = 1; q < o.size(); ++q) for (auto x : group(o[q])) I.s.push_back(source(x)); I.t = F32; emit(I); return; }
            bool ld = w[1] == "load"; I.op = ld ? O_WMMALD : O_WMMAST; I.bop = has("col"); I.sub = has("a") ? 0 : has("b") ? 1 : 2;
            for (auto x : group(o[ld ? 0 : 1])) (ld ? I.d : I.s).push_back(ld ? dest(x) : source(x)); I.extra = {address(o[ld ? 1 : 0], I.off, I.sp), source(o[2])}; emit(I); return;
        }
        if (k == "ldmatrix" || k == "stmatrix") {
            I.op = k == "ldmatrix" ? O_LDMATRIX : O_STMATRIX; I.sync = true; I.sub = has("trans"); if (!has("m8n8")) fail("ldmatrix shape"); bool ld = I.op == O_LDMATRIX; if (I.t != B16 && I.t != B8) fail("ldmatrix type");
            for (auto x : group(o[ld ? 0 : 1])) (ld ? I.d : I.s).push_back(ld ? dest(x) : source(x)); I.extra = {address(o[ld ? 1 : 0], I.off, I.sp)}; I.sp = SHARED; emit(I); return;
        }
        if (k == "cp") {
            if (has("prefetch")) { I.op = O_PREFETCH; I.extra = {address(o[0], I.off, GENERIC)}; I.s = {source(o[1])}; emit(I); return; }
            if (has("bulk") && (has("commit_group") || has("wait_group"))) { I.op = O_NOP; emit(I); return; }
            if (has("commit_group")) { I.op = O_CPCOMMIT; emit(I); return; }
            if (has("wait_group") || has("wait_all")) { I.op = O_CPWAIT; I.off = has("wait_all") ? -1 : i64(number(o[0])); emit(I); return; }
            if (has("bulk") && has("tensor")) {
                I.op = O_CPTENSOR; if (!has("global")) fail("tensor copy"); i64 off; I.extra = {address(o[0], I.off, SHARED)}; auto in = split(trim(o[1]).substr(1, trim(o[1]).size() - 2), ','); I.extra.push_back(source(in[0]));
                I.extra.push_back(address(o[2], off, SHARED)); I.dw = int(off); for (auto x : group(in[1])) I.s.push_back(source(x)); emit(I); return; }
            if (has("bulk")) { I.op = O_CPBULK; i64 a, b, c; I.extra = {address(o[0], a, SHARED), address(o[1], b, GLOBAL), source(o[2]), address(o[3], c, SHARED)}; I.targets = {int(a), int(b), int(c)}; emit(I); return; }
            I.op = O_CPASYNC; i64 a, b; I.extra = {address(o[0], a, SHARED), address(o[1], b, GLOBAL), source(o[2])}; if (o.size() > 3 && isdigit((unsigned char)o[3][0])) I.extra.push_back(source(o[3])); else if (o.size() > 4) I.extra.push_back(source(o[3])); I.targets = {int(a), int(b)}; emit(I); return;
        }
        if (k == "mbarrier") {
            I.op = O_MBAR; I.sub = has("init") ? 0 : has("arrive") ? (has("expect_tx") ? 2 : 1) : has("expect_tx") ? 3 : has("test_wait") || has("try_wait") ? 4 : 9; if (I.sub == 9) fail("mbarrier"); I.bop = has("relaxed");
            size_t q = 0; if (o[0][0] != '[') I.d = {dest(o[q++])}; I.extra = {address(o[q++], I.off, SHARED)}; for (; q < o.size(); ++q) I.s.push_back(source(o[q])); emit(I); return;
        }
        if (k == "nanosleep") { I.op = O_YIELD; emit(I); return; }
        if (k == "discard") { I.op = O_DISCARD; I.extra = {address(o[0], I.off, GLOBAL)}; I.s = {source(o[1])}; emit(I); return; }
        if (k == "prefetch") { I.op = O_PREFETCH; I.extra = {address(o[0], I.off, GENERIC)}; I.s = {constant(1)}; emit(I); return; }
        if (k == "griddepcontrol") { I.op = has("wait") ? O_BEFORE : O_NEXT; emit(I); return; }
        if ((k == "membar" || k == "fence") && !has("proxy")) { I.op = O_FENCE; I.sem = k == "membar" || has("sc") ? 7 : 3; emit(I); return; }
        if (k == "membar" || k == "fence" || k == "prefetchu" || k == "setmaxnreg" || k == "nop") { I.op = O_NOP; emit(I); return; }
        if (k == "createpolicy") { I.op = O_MOV; I.t = B64; I.d = {dest(o[0], &dt)}; I.dw = 8; I.s = {constant(0)}; emit(I); return; }
        fail("unknown instruction " + string(opc));
    }
    const Var* local_param(const string& n) { for (int s = stack.back(); s >= 0; s = scopes[s].parent) { auto it = scopes[s].vars.find(n); if (it != scopes[s].vars.end()) return &it->second; } return nullptr; }
};

// ptxas may fuse a multiply with the sum or difference that uses it if neither names a rounding mode, which changes the last bit.
// This finds such pairs, and those that can't be fused because they name one. The multiply then keeps its factors, and the sum
// knows where. `Run::fuse` says whether to use them.
static void fuse_pairs(Program& p) {
    vector<const Ins*> made(p.slots, nullptr); vector<int> times(p.slots, 0); std::unordered_map<int, u64> known(p.constants.begin(), p.constants.end());
    for (auto& i : p.code) for (int d : i.d) if (d >= 0 && d < int(times.size())) { made[d] = &i; ++times[d]; }
    // How many bits a number of type `t` needs at most. A product is exact, so that fusing it changes nothing, if its factors need
    // no more together than the type has, or if one is a power of two. This leaves out products that are too small for the type.
    auto bits = [&](auto& self, int at, T t, int turn) -> int {
        const int all = t == F32 ? 24 : 53;
        if (auto k = known.find(at); k != known.end()) { u64 m = k->second << (t == F32 ? 41 : 12); return m ? 65 - std::countr_zero(m) : 1; }
        if (turn > 8 || at < 0 || at >= int(times.size()) || times[at] != 1) return all;
        const Ins& i = *made[at];
        if (i.op == O_CVT) return i.t != t ? all : i.t2 == F32 ? 24 : i.t2 == F16 ? 11 : i.t2 == BF16 ? 8 : is_float(i.t2) ? all : std::min(all, 8 * bytes_of(i.t2));
        if ((i.op == O_MOV && !i.sub && i.s.size() == 1) || (i.t == t && (i.op == O_NEG || i.op == O_ABS))) return self(self, i.s[0], t, turn + 1);
        return all;
    };
    auto exact = [&](const Ins& mul) {
        if (mul.t != F32 && mul.t != F64) return false; int a = bits(bits, mul.s[0], mul.t, 0), b = bits(bits, mul.s[1], mul.t, 0);
        return a == 1 || b == 1 || a + b <= (mul.t == F32 ? 24 : 53);
    };
    // Adding a product to zero or to infinity comes to the same too, fused or not.
    auto neutral = [&](int at, T t) {
        for (int turn = 0; turn < 8 && at >= 0 && at < int(times.size()) && times[at] == 1 && made[at]->op == O_MOV && !made[at]->sub && made[at]->s.size() == 1; ++turn) at = made[at]->s[0];
        auto k = known.find(at); if (k == known.end() || (t != F32 && t != F64)) return false;
        u64 m = k->second << (t == F32 ? 33 : 1); return m == 0 || m == (t == F32 ? 0xFFull << 56 : 0x7FFull << 53);
    };
    for (auto& i : p.code) if ((i.t == F32 || i.t == F64 || i.t == F32X2) && i.rnd == RN && !i.sat && (i.op == O_ADD || i.op == O_SUB)) for (int k = 0; k < 2; ++k) {
        int at = i.s[k]; u8 sign = k == 1 && i.op == O_SUB; const Ins* from = nullptr;
        for (int turn = 0; turn < 8 && at >= 0 && at < int(times.size()) && times[at] == 1; ++turn) {
            from = made[at]; if (from->op == O_NEG && from->t == i.t) sign ^= 1; else if (from->op != O_MOV || from->sub || from->s.size() != 1) break;
            at = from->s[0]; from = nullptr;
        }
        if (!from || from->op != O_MUL || from->rnd != RN || from->sat || from->t != i.t) continue;
        Ins& mul = const_cast<Ins&>(*from); if (mul.keep < 0) { mul.keep = p.slots; p.slots += 2; }
        i.ways[k] = {mul.keep, sign, i.open && mul.open, exact(mul) || neutral(i.s[1 - k], i.t), int(&mul - p.code.data())};
    }
}

Program& Module::program(const string& name) {
    std::lock_guard<std::mutex> g(lock); auto& p = programs[name];
    if (!p) { auto q = std::make_unique<Program>(); q->name = name; if (!entries.count(name)) fail("no kernel " + name); Compiler c(*this, *q); c.entry(name); fuse_pairs(*q); for (auto& i : q->code) if ((i.op == O_LD || i.op == O_ST) && (i.sp == SHARED || i.sp == GENERIC)) q->fine = std::min(q->fine, u64(bytes_of(i.t))); p = std::move(q); }
    return *p;
}

// ---------------------------------------------------------------- running
// Who knows of what, by NVIDIA's memory model (section 8 of the PTX manual), for each lane. A lane counts its steps, and a new one begins with each
// thing that hands on what it did. A `Page` has for each thread of a block the step before which somebody knows all it did, and `Far` a page for each block.
using Page = vector<u32>; using PageP = std::shared_ptr<const Page>; using Far = vector<PageP>; using FarP = std::shared_ptr<const Far>;
static PageP both(const PageP& a, const PageP& b) {
    if (a == b || !b) return a; if (!a) return b;
    bool less = false, more = false; for (size_t k = 0; k < a->size(); ++k) { less |= (*a)[k] < (*b)[k]; more |= (*a)[k] > (*b)[k]; }
    if (!less) return a; if (!more) return b;
    auto it = std::make_shared<Page>(*a); for (size_t k = 0; k < it->size(); ++k) (*it)[k] = std::max((*it)[k], (*b)[k]); return it;
}
static FarP both(const FarP& a, const FarP& b) {
    if (a == b || !b) return a; if (!a) return b;
    vector<std::pair<size_t, PageP>> other; bool more = false; for (size_t k = 0; k < a->size(); ++k) if ((*a)[k] != (*b)[k]) { auto it = both((*a)[k], (*b)[k]); more |= it != (*b)[k]; if (it != (*a)[k]) other.push_back({k, it}); }
    if (other.empty()) return a; if (!more) return b;
    auto it = std::make_shared<Far>(*a); for (auto& [k, page] : other) (*it)[k] = page; return it;
}
struct Past { PageP near; FarP far; u32 step = 0; FarP all; bool system = false; };  // what a lane knew at its last fence, `all` as one thing, and whether the fence was for the system
struct Knows { u32 step = 1; PageP near; FarP far, last; Past gave[2]; FarP saw[3], fenced, met; };  // `gave` and `saw` at fences for the block and for the GPU: what a later write hands on, and what earlier reads saw, which counts from the next fence. The third is what the CPU or the network card handed on, for a fence for the system
// All full fences (`membar`) of a grid happen in one order. If a lane wrote a word after one, and another lane read it, then a full fence after the read comes
// after the first, and knows all that the first knew. The writing and reading may be relaxed. `fenced` is what those fences knew that come before this lane's
// place, by barriers of its block, and `met` what those knew that came before a write which it, or a lane before it, has seen.
struct Word { FarP far, near, fenced; int by = -1, block = -1; };  // what is handed on with the value of a word: for all, by this block or by several (-2), and for one block alone
struct Seen { u32 era = 0; vector<u64> by; };  // the lanes that read some bytes since the last write, but for those that all lanes know of since a barrier
struct Buffer { u64 at, size; bool writable; string name; u64* wrote = nullptr; u8* both = nullptr; int early = 0; u8* ways = nullptr; u32 *still = nullptr, *changed = nullptr; std::unordered_map<u64, Seen> seen; vector<u16> came, went; };  // `both`: whether the launch writes a byte, so that its readers matter too. `early`: 1 if a lane read it before it waited for the kernel before, 2 if one wrote to it
struct Group { int pc; u32 mask; };
// The CPU and the network card, which are no lanes. They wrote these bytes, or with `sent` read them, and then raised these flags. `first` says that a launch
// that looks at the flag at all must have done so before it touches the bytes. Otherwise only what comes after the look counts.
struct Span { u64 at, size; bool sent; vector<std::pair<int, bool>> by; };
struct Outside { vector<u64> flags; vector<char> up; vector<Span> spans; };
struct Copy { u64 to, from; u32 size, have; int group; const Ins* by; int lane; };
struct Warp {
    vector<Copy> copies; int groups[32] = {}; u32 carry = 0; u32 waited = 0;  // `waited` has the lanes that waited for the kernel before
    vector<u64> r; vector<u8> local; u32 alive = 0; vector<Group> run, parked, barred; int id = 0; int turn = 0; 
    vector<Knows> knows;
    struct Red { int slot, op; }; vector<std::pair<const Ins*, u32>> reds;
};
// `wrote` and `seen` say who touched each byte of shared memory, `words` what its flags hand on, and `ends` what a barrier there does: what those know who
// arrived in this phase, and in the one that ended last. `first` says who wrote a byte first: whoever reads it must know of that, or it may still see what was there before. `era` is the number of the last barrier that all lanes passed.
struct Block { vector<Warp> warps; vector<u8> shared; vector<u64> wrote, first; int index = 0; std::map<u64, vector<Copy>> bulk; bool made = false; u32 cta[3]; u32 era = 1; vector<Seen> seen; std::unordered_map<u64, Word> words; std::map<u32, std::array<FarP, 2>> ends; };
// `swizzle` has the bytes in which a row's parts of 16 bytes change places, or 0.
struct Tmap { u64 magic, base; u32 rank, elem, dims[3], box[3]; u64 stride[2]; u32 swizzle, unused; };

// What the sums of two kernels come to that have the same factors and the same third number. The first runs, with `mode` 1, note
// those of the sums that ptxas may fuse, where it matters. The next, with 2, note what every sum of a product and a number makes
// of them, in either kernel. With `named` the first runs note those that say `fma` too, and what
// nobody wrote to shared memory is zero: with random bytes, rows that don't exist would have sums, and others in each kernel.
struct Trace {
    struct Seen { const Module* module; const Program* program; int ins; u64 result; };
    static constexpr size_t MOST = 1 << 22;
    int mode = 0; bool named = false; std::mutex lock; std::unordered_map<u64, vector<Seen>> sums;
    static u64 mix(u64 x) { x = (x ^ x >> 31) * 0x9E3779B97F4A7C15ull; x = (x ^ x >> 29) * 0xBF58476D1CE4E5B9ull; return x ^ x >> 32; }
};
static Trace g_trace;

struct Run {
    Program& p; vector<Buffer> bufs; vector<u8> params; int grid[3], block[3]; u64 dyn = 0, limit = 0; int jobs = 1; int flip = -1, fuse = 0; bool reverse = false, races = false, brief = false; std::set<int> weak; u64 seed = 0;
    std::atomic<u64> done_ins{0}; std::mutex lock; string error; std::atomic<bool> stop{false}; std::set<string> notes; std::atomic<int> finished{0};
    int threads_in_block = 0; vector<Module*> mods; std::atomic<bool> progress{false};
    vector<int> only;  // the blocks to run, or none for all
    const Module* module = nullptr; Trace* trace = nullptr;
    void act(Block& b, Warp& w, Ins& i, u32 m);
    template <class V> void compare_sum(Ins& i, u32 m, const u64* x, const u64* y, u8 minus, const u64* z, bool less, const u64* made, bool ask);
    explicit Run(Program& p) : p(p) {}
    std::atomic<bool> waits{false}, goes{false};  // Some lane waited for the kernel before (`griddepcontrol.wait`), or let the next one start.
    int scales[2] = {0, 0}; std::atomic<int> differ{0};  // See `px_scales` and `px_differ`.
    std::atomic<u64> hinted{0};  // A sum over the cache lines that were prefetched, whose order doesn't matter.
    void hint(u64 a, u64 n) {
        for (u64 line = a / 128; line * 128 < a + n; ++line) {
            u64 x = line * 128; for (size_t q = 0; q < bufs.size(); ++q) if (x + 128 > bufs[q].at && x < bufs[q].at + bufs[q].size) { x = (q + 1) << 48 | (x + 128 - bufs[q].at) / 128; break; }
            x = (x ^ x >> 31) * 0x9E3779B97F4A7C15ull; x = (x ^ x >> 29) * 0xBF58476D1CE4E5B9ull; hinted += x ^ x >> 32;
        }
    }
    void note(const string& s) { std::lock_guard<std::mutex> g(lock); if (notes.size() < 20) notes.insert(s); }
    bool weaker(const Ins& i) const { return !weak.empty() && weak.contains(int(&i - p.code.data())); }
    int blocks() const { return grid[0] * grid[1] * grid[2]; }
    // What the CPU and the card handed on. In `Far` they come after all blocks, with a step for each flag. `looked` says at which flags a lane looked, `held`
    // which of them a lane that ended had taken over, and `strange` who touched bytes without that.
    Outside given; vector<FarP> hands; std::unordered_map<u64, int> flag_of; vector<char> looked, held; std::map<int, string> strange;
    void outside(Outside it) {
        given = std::move(it); const size_t n = given.flags.size(); looked.assign(n, 0); held.assign(n, 0);
        for (size_t k = 0; k < n; ++k) {
            flag_of[given.flags[k]] = int(k); auto page = std::make_shared<Page>(n, 0); (*page)[k] = 1; auto far = std::make_shared<Far>(size_t(blocks()) + 1); (*far)[blocks()] = page; hands.push_back(given.up[k] ? far : nullptr);
        }
        for (size_t k = 0; k < given.spans.size(); ++k) { auto& at = given.spans[k]; for (auto& q : bufs) if (at.at >= q.at && at.at + at.size <= q.at + q.size) { auto& its = at.sent ? q.went : q.came; its.resize(q.size); std::fill_n(its.begin() + (at.at - q.at), at.size, u16(k + 1)); } }
    }
    bool took(const Warp& w, int lane, int flag) const { auto& far = w.knows[lane].far; return far && (*far)[blocks()] && (*(*far)[blocks()])[flag]; }
    // A lane touches bytes. `order` is locked.
    void touch(const Ins& i, const Block& b, const Warp& w, int lane, Buffer& q, u64 at, u64 n, bool write) {
        u16 was = 0;
        for (u64 k = at; k < at + n; ++k) for (auto* its : {&q.came, &q.went}) if (!its->empty() && (*its)[k] && (write || its == &q.came)) {
            const u16 it = (*its)[k]; if (write) (*its)[k] = 0; if (it == was) continue; was = it; auto& span = given.spans[it - 1];
            for (auto [flag, first] : span.by) if ((first || looked[flag]) && !strange.contains(flag) && !took(w, lane, flag))
                strange[flag] = "unordered: block " + std::to_string(b.index) + " thread " + std::to_string(w.id * 32 + lane) + (write ? " writes" : " reads") + " what the CPU or the card " + (span.sent ? "read" : "wrote") + " before it raised " + where(given.flags[flag]) + ", at " + q.name + "+" + std::to_string(k) + " in `" + i.text.substr(0, 120) + "`";
        }
    }
    string where(u64 a) const { for (auto& q : bufs) if (a >= q.at && a < q.at + q.size) return q.name + "+" + std::to_string(a - q.at); return "a flag"; }
    // What a lane knows when it ends, the launch hands on.
    void leave(const Warp& w, u32 m) { if (!races || given.flags.empty()) return; std::lock_guard<std::recursive_mutex> g(order); for (u32 x = m; x; x &= x - 1) for (size_t k = 0; k < held.size(); ++k) held[k] |= took(w, __builtin_ctz(x), int(k)); }
    void strangers() {
        for (auto& [flag, text] : strange) if (looked[flag]) notes.insert(text);
        for (size_t k = 0; k < held.size(); ++k) if (looked[k] && given.up[k] && !held[k]) notes.insert("unordered: a lane saw " + where(given.flags[k]) + ", which the CPU or the card had raised, and none took over what came before it");
    }

    [[noreturn]] void bad(const Ins& i, const Block& b, const Warp& w, int lane, const string& what) {
        char at[160]; snprintf(at, sizeof at, " [block %u,%u,%u warp %d lane %d]", b.cta[0], b.cta[1], b.cta[2], w.id, lane); fail(what + at + " at `" + i.text.substr(0, 220) + "` (instruction " + std::to_string(&i - p.code.data()) + ")");
    }
    std::set<const Ins*> raced;
    void note_race(const Ins& i, const string& s) { std::lock_guard<std::mutex> g(lock); if (raced.insert(&i).second && raced.size() <= 6) notes.insert(s); }
    void fill(Ins& i, Block& b, Warp& w, int lane, u64 to, u64 n) { for (u64 q = 0; q < n; ) { u64 k = n - q >= 16 ? 16 : n - q >= 8 ? 8 : 4; memset(mem(i, b, w, lane, SHARED, to + q, k, true), 0xA5, k); q += k; } }
    void finish(Ins& i, Block& b, Warp& w, const Copy& c, bool check) {
        u8* to = check ? mem(i, b, w, c.lane, SHARED, c.to, c.size, true) : b.shared.data() + c.to; memset(to, 0, c.size);
        quiet = true; if (c.have) memcpy(to, mem(i, b, w, c.lane, GLOBAL, c.from, c.have, false), c.have); quiet = false;  // `meet` looked when the lane asked
    }
    // Who touched each byte, as the block, the thread and its step. It's a race if one of two writes, they aren't both atomic or volatile, and the second doesn't
    // know of the first: from a barrier, or from a flag or a counter that hands it on. A shuffle or a vote hands on nothing.
    static constexpr u64 SOFT = 1ull << 29;
    std::recursive_mutex order; std::unordered_map<u64, Word> words; static thread_local bool quiet; FarP rung; std::set<u64> bells;  // what is handed on with flags for the CPU and the network card, and which these are
    static u64 step(const Ins& i, const Block& b, const Warp& w, int lane) { return u64(b.index + 1) << 40 | u64(w.id * 32 + lane) << 30 | (i.soft ? SOFT : 0) | w.knows[lane].step; }
    static bool knows(const Block& b, const Warp& w, int lane, u64 it) {
        const int block = int(it >> 40) - 1, thread = int(it >> 30 & 1023); const u32 at = it & (SOFT - 1); auto& k = w.knows[lane];
        if (block == b.index) return thread == w.id * 32 + lane || (k.near && (*k.near)[thread] > at);
        return k.far && (*k.far)[block] && (*(*k.far)[block])[thread] > at;
    }
    void apart(const Ins& i, const Block& b, const Warp& w, int lane, bool write, u64 it, const char* what, const string& where) {
        note_race(i, "unordered: block " + std::to_string(b.index) + " thread " + std::to_string(w.id * 32 + lane) + (write ? " writes" : " reads") + " what block " + std::to_string(int(it >> 40) - 1) + " thread " + std::to_string(it >> 30 & 1023) + what + ", at " + where + " in `" + i.text.substr(0, 120) + "`");
    }
    bool reads(const Ins& i, const Block& b, const Warp& w, int lane, Seen& seen, u64 me, bool write, const string& where) {
        const bool soft = me & SOFT; size_t left = 0;
        for (u64 it : seen.by) {
            if (it >> 30 == me >> 30 && (it & SOFT) == (me & SOFT)) continue;
            bool known = knows(b, w, lane, it); if (write && !known && !(soft && it & SOFT)) { apart(i, b, w, lane, write, it, " read", where); return false; }
            if (!known) seen.by[left++] = it;
        }
        seen.by.resize(left); if (!write) seen.by.push_back(me); return true;
    }
    std::set<std::pair<const Ins*, const Buffer*>> loose;
    void meet(const Ins& i, const Block& b, const Warp& w, int lane, Buffer& q, u64 at, u64 n, bool write) {
        std::lock_guard<std::recursive_mutex> g(order); const u64 me = step(i, b, w, lane); if (!q.came.empty() || !q.went.empty()) touch(i, b, w, lane, q, at, n, write);
        if (write && !i.soft) for (u64 k = at; k < at + n; ++k) if (u64 last = q.wrote[k]; last && !(last & SOFT) && last >> 40 != me >> 40) { std::lock_guard<std::mutex> h(lock); notes.insert("over " + q.name); break; }
        // No race, but the lane may just as well see what was there before. That is fine for a flag, a counter or a fault, and not for what they announce.
        if (i.soft && !write && !(i.sem & 1)) for (u64 k = at; k < at + n; ++k) if (u64 last = q.wrote[k]; last & SOFT && !knows(b, w, lane, last)) {
            std::lock_guard<std::mutex> h(lock); if (loose.insert({&i, &q}).second) notes.insert("loose " + q.name + "+" + std::to_string(k) + " in `" + i.text.substr(0, 90) + "` (" + std::to_string(&i - p.code.data()) + ")"); break; }
        for (u64 k = at; k < at + n; ++k) {
            if (u64 last = q.wrote[k]; last && !(i.soft && last & SOFT) && !knows(b, w, lane, last)) return apart(i, b, w, lane, write, last, " wrote", q.name + "+" + std::to_string(k));
            if (write) { if (auto it = q.seen.find(k); it != q.seen.end()) { if (!reads(i, b, w, lane, it->second, me, true, q.name + "+" + std::to_string(k))) return; if (it->second.by.empty()) q.seen.erase(it); } q.wrote[k] = me; }
            else if (q.both[k]) reads(i, b, w, lane, q.seen[k], me, false, "");
        }
    }
    void meet_shared(const Ins& i, Block& b, const Warp& w, int lane, u64 at, u64 n, bool write) {
        const u64 me = step(i, b, w, lane); auto where = [&](u64 k) { return "shared+" + std::to_string(k); };
        // A plain access that doesn't know of the last write is a race anyway. One with an order may see any value that the word had, but it must have had one.
        if (i.soft && (!write || i.op == O_ATOM)) for (u64 k = at; k < at + n; ++k) if (b.first[k] && !knows(b, w, lane, b.first[k]) && !knows(b, w, lane, b.wrote[k])) return apart(i, b, w, lane, false, b.first[k], " wrote first of all, and may still see what was there before", where(k));
        for (u64 k = at; k < at + n; ++k) { if (write && !b.first[k]) b.first[k] = me; if (u64 last = b.wrote[k]; last && !(i.soft && last & SOFT) && !knows(b, w, lane, last)) return apart(i, b, w, lane, write, last, " wrote", where(k)); if (write) b.wrote[k] = me; }
        for (u64 k = at / p.fine; k <= (at + n - 1) / p.fine; ++k) {
            auto& it = b.seen[k]; if (it.era != b.era) { it.era = b.era; it.by.clear(); }
            if (!write && !it.by.empty() && it.by.back() == me) continue;
            if (!reads(i, b, w, lane, it, me, write, where(k * p.fine))) return;
        }
    }
    FarP all(const Block& b, int thread, const PageP& near, const FarP& far, u32 step) {
        auto page = near ? std::make_shared<Page>(*near) : std::make_shared<Page>(threads_in_block, 0); (*page)[thread] = step;
        auto it = far ? std::make_shared<Far>(*far) : std::make_shared<Far>(size_t(blocks()) + 1); (*it)[b.index] = page; return it;
    }
    static void learn(const Block& b, Knows& k, const FarP& it) { if (it && it != k.last) { k.last = it; k.near = both(k.near, (*it)[b.index]); k.far = both(k.far, it); } }
    // What a word hands on that a lane has read or written with an order, or volatile. `order` is locked.
    void pass(const Ins& i, Block& b, Warp& w, int lane, Space sp, u64 a, bool read, bool write) {
        const bool shared = sp == SHARED || (a & TAG_MASK) == TAG_SHARED, wide = i.reach >= 3; const u8 sem = weaker(i) ? 0 : i.sem; if (!shared && a & TAG_MASK) return;
        Word& at = shared ? b.words[u32(a)] : words[a]; Knows& k = w.knows[lane];
        if (read && !shared && !flag_of.empty()) if (auto it = flag_of.find(a); it != flag_of.end()) { looked[it->second] = 1; if (i.reach == 4) { if (sem & 1) learn(b, k, hands[it->second]); else k.saw[2] = both(k.saw[2], hands[it->second]); } }
        if (read) {
            const bool own = at.by == b.index; FarP near = at.block == b.index ? at.near : nullptr;
            if (sem & 1) { if (wide || own) learn(b, k, at.far); learn(b, k, near); }
            else { if (own) k.saw[0] = both(k.saw[0], at.far); else if (wide) k.saw[1] = both(k.saw[1], at.far); k.saw[0] = both(k.saw[0], near); }
            if (wide) k.met = both(k.met, at.fenced);
        }
        if (!write) return;
        FarP give[2]; const int thread = w.id * 32 + lane;
        if (sem & 2) { ++k.step; give[wide] = all(b, thread, k.near, k.far, k.step); }
        else for (int q = 0; q <= int(wide); ++q) if (auto& it = k.gave[q]; it.step) { if (!it.all) it.all = all(b, thread, it.near, it.far, it.step); give[q] = it.all; }
        if (!shared && i.reach == 4 && give[1] && (sem & 2 || k.gave[1].system)) { rung = both(rung, give[1]); bells.insert(a & ~7ull); }
        if (!read) at = Word();
        if (wide) at.fenced = both(at.fenced, k.fenced);
        if (give[1]) { at.by = at.far && at.by != b.index ? -2 : b.index; at.far = both(at.far, give[1]); }
        if (give[0] && give[0] != give[1]) { at.near = at.block == b.index ? both(at.near, give[0]) : give[0]; at.block = b.index; }
    }
    void fence(const Block& b, Warp& w, int lane, int reach, bool full) {
        const bool wide = reach >= 3;
        Knows& k = w.knows[lane]; learn(b, k, k.saw[0]); k.saw[0] = nullptr; if (wide) { learn(b, k, k.saw[1]); k.saw[1] = nullptr; } if (reach == 4) { learn(b, k, k.saw[2]); k.saw[2] = nullptr; }
        if (wide && full) { learn(b, k, k.met); k.met = nullptr; }
        ++k.step; k.gave[0] = {k.near, k.far, k.step, nullptr, reach == 4}; if (wide) k.gave[1] = k.gave[0];
        if (wide && full) { auto it = all(b, w.id * 32 + lane, k.near, k.far, k.step); k.gave[1].all = k.gave[0].all = it; k.fenced = both(k.fenced, it); }
    }
    // What a launch wrote and rang for, but not in order. It doesn't matter for the flags with which it rang. Only the buffers that the CPU or the card reads matter, and the caller knows them.
    // The words with which it rang are a note too: a kernel that forgets the order rings no bell at all.
    void unsent() {
        if (!rung) return;
        for (u64 a : bells) notes.insert("bell " + where(a));
        for (auto& q : bufs) if (q.wrote) { u64 n = 0, first = 0; for (u64 k = 0; k < q.size; ++k) if (u64 it = q.wrote[k]; it && !((it & SOFT) && bells.contains(q.at + k & ~7ull))) { auto& page = (*rung)[(it >> 40) - 1]; if (!page || (*page)[it >> 30 & 1023] <= (it & (SOFT - 1))) { if (!n++) first = k; } }
            if (n) { u64 it = q.wrote[first]; notes.insert("unsent " + q.name + ": " + std::to_string(n) + " bytes, the first at " + std::to_string(first) + " by block " + std::to_string((it >> 40) - 1) + " thread " + std::to_string(it >> 30 & 1023)); } }
    }
    // These lanes of a block have passed a barrier together.
    void join(vector<std::pair<Warp*, u32>> who) {
        PageP near; FarP far, fenced, met; for (auto& [w, m] : who) for (u32 x = m; x; x &= x - 1) { auto& k = w->knows[__builtin_ctz(x)]; near = both(near, k.near); far = both(far, k.far); fenced = both(fenced, k.fenced); met = both(met, k.met); }
        auto page = near ? std::make_shared<Page>(*near) : std::make_shared<Page>(threads_in_block, 0);
        for (auto& [w, m] : who) for (u32 x = m; x; x &= x - 1) { int l = __builtin_ctz(x); (*page)[w->id * 32 + l] = ++w->knows[l].step; }
        for (auto& [w, m] : who) for (u32 x = m; x; x &= x - 1) { auto& k = w->knows[__builtin_ctz(x)]; k.near = page; k.far = far; k.fenced = fenced; k.met = met; }
    }
    static void early(Buffer& q, const Warp& w, int lane, bool write) { if (!(w.waited >> lane & 1)) { int bit = write ? 2 : 1; if (!(__atomic_load_n(&q.early, __ATOMIC_RELAXED) & bit)) __atomic_fetch_or(&q.early, bit, __ATOMIC_RELAXED); } }
    // See `px_watch`.
    static void watch(const Ins& i, u8* ways, u64 n, bool write) {
        u8 bit = i.op == O_ATOM ? 2 : write ? i.soft ? 4 : 1 : i.soft ? 8 : 16;
        for (u64 k = 0; k < n; ++k) if (!(__atomic_load_n(ways + k, __ATOMIC_RELAXED) & bit)) __atomic_fetch_or(ways + k, bit, __ATOMIC_RELAXED);
    }
    // Which load with .nc was at a byte, and which write, as the number of the instruction and 1. NVIDIA's memory model leaves such
    // loads out (section 8.1 of the PTX manual), so where a launch also writes, nothing makes it see the new value, no barrier either.
    void changes(const Ins& i, Buffer& q, u64 at, u64 n, bool write) {
        if (u32* its = write ? q.changed : i.still ? q.still : nullptr) for (u64 k = at; k < at + n; ++k) __atomic_store_n(its + k, u32(&i - p.code.data() + 1), __ATOMIC_RELAXED);
    }
    void changed() {
        std::set<std::pair<u32, u32>> had;
        for (auto& q : bufs) if (q.still) for (u64 k = 0; k < q.size && had.size() < 3; ++k) if (q.still[k] && q.changed[k] && had.insert({q.still[k], q.changed[k]}).second)
            notes.insert("still: `" + p.code[q.still[k] - 1].text.substr(0, 120) + "` reads " + q.name + "+" + std::to_string(k) + ", and `" + p.code[q.changed[k] - 1].text.substr(0, 120) + "` writes there");
    }
    void asks(const Warp& w, int lane, u64 a) { for (auto& q : bufs) if (a >= q.at && a < q.at + q.size) { early(q, w, lane, false); return; } }  // an asynchronous copy
    u8* mem(Ins& i, Block& b, Warp& w, int lane, Space sp, u64 a, u64 n, bool write) {
        if (sp == SHARED) a = u32(a); else if (sp == LOCAL) a = u32(a);
        if (sp == GENERIC || sp == GLOBAL) { u64 tag = a & TAG_MASK; if (tag == TAG_SHARED) { sp = SHARED; a &= ~TAG_MASK; } else if (tag == TAG_LOCAL) { sp = LOCAL; a &= ~TAG_MASK; } else if (tag == TAG_PARAM) { a &= ~TAG_MASK; if (a + n > params.size() || write) bad(i, b, w, lane, "outside of the parameters"); return params.data() + a; } }
        u64 al = std::min<u64>(n, 16); if (a % al) bad(i, b, w, lane, "misaligned address " + std::to_string(a));
        if (sp == SHARED) { if (a + n > b.shared.size()) bad(i, b, w, lane, "shared memory has " + std::to_string(b.shared.size()) + " bytes, not " + std::to_string(a + n)); if (races && !quiet) meet_shared(i, b, w, lane, a, n, write); return b.shared.data() + a; }
        if (sp == LOCAL) { if (a + n > p.local_bytes) bad(i, b, w, lane, "outside of local memory"); return w.local.data() + lane * p.local_stride() + a; }
        auto seen = [&](Buffer& q) { early(q, w, lane, write); if (q.still) changes(i, q, a - q.at, n, write); if (q.ways) watch(i, q.ways + (a - q.at), n, write); if (races && !quiet && q.wrote) meet(i, b, w, lane, q, a - q.at, n, write); return reinterpret_cast<u8*>(a); };
        int c = i.cache.load(std::memory_order_relaxed);
        if (c < int(bufs.size()) && a >= bufs[c].at && a + n <= bufs[c].at + bufs[c].size && (!write || bufs[c].writable)) return seen(bufs[c]);
        for (size_t q = 0; q < bufs.size(); ++q) if (a >= bufs[q].at && a + n <= bufs[q].at + bufs[q].size) { if (write && !bufs[q].writable) bad(i, b, w, lane, "writes to " + bufs[q].name); i.cache.store(int(q), std::memory_order_relaxed); return seen(bufs[q]); }
        string near = "nothing"; u64 best = ~0ull; for (auto& q : bufs) { u64 d = a >= q.at ? a - q.at : q.at - a; if (d < best) { best = d; near = q.name + (a >= q.at ? "+" : "-") + std::to_string(d) + " of " + std::to_string(q.size); } }
        bad(i, b, w, lane, (write ? "writes " : "reads ") + std::to_string(n) + " bytes at " + near);
    }
    // Nothing says what a register holds before a kernel writes to it, so it's something else in each run, block and warp.
    void junk(Warp& w, int index, size_t q) {
        u64 g = seed * 77 + index * 1315423911ull + q * 2654435761ull + 0x1234567;
        for (auto& it : p.registers) for (size_t k = size_t(it.at) * 32; k < size_t(it.at + it.n) * 32; ++k) { g ^= g << 13; g ^= g >> 7; g ^= g << 17; w.r[k] = g & it.mask; }
    }
    void make(Block& b, int index) {
        b.cta[0] = index % grid[0]; b.cta[1] = index / grid[0] % grid[1]; b.cta[2] = index / grid[0] / grid[1];
        b.shared.resize(p.shared_bytes + dyn); b.index = index; if (races) { b.wrote.assign(b.shared.size(), 0); b.first.assign(b.shared.size(), 0); b.seen.resize(b.shared.size() / p.fine + 1); } u64 x = seed * 0x9E3779B97F4A7C15ull + index + 1; for (auto& c : b.shared) { x = x * 6364136223846793005ull + 1442695040888963407ull; c = trace && trace->named ? 0 : u8(x >> 56); }
        int n = threads_in_block; b.warps.resize((n + 31) / 32);
        for (size_t q = 0; q < b.warps.size(); ++q) {
            Warp& w = b.warps[q]; w.id = int(q); if (races) w.knows.resize(32); w.r.assign(size_t(p.slots) * 32, 0); junk(w, index, q); w.local.assign(p.local_stride() * 32, 0xAB); int lanes = std::min(32, n - int(q) * 32); w.alive = lanes == 32 ? ~0u : (1u << lanes) - 1;
            for (int l = 0; l < 32; ++l) {
                int t = int(q) * 32 + l; auto set = [&](int s, u64 v) { w.r[size_t(s) * 32 + l] = v; };
                set(TIDX, t % block[0]); set(TIDY, t / block[0] % block[1]); set(TIDZ, t / block[0] / block[1]); for (int c = 0; c < 3; ++c) { set(NTIDX + c, block[c]); set(CTAX + c, b.cta[c]); set(NCTAX + c, grid[c]); }
                set(LANEID, l); set(WARPID, q); set(NWARPID, b.warps.size()); set(LMEQ, 1u << l); set(LMLT, (1u << l) - 1); set(LMLE, (2ull << l) - 1 & 0xFFFFFFFF); set(LMGE, u32(~((1u << l) - 1))); set(LMGT, u32(~((2ull << l) - 1))); set(SMEMDYN, dyn); set(SMEMTOT, p.shared_bytes + dyn); set(SMID, index % 20); set(GRIDID, 0);
                for (auto& [s, v] : p.constants) set(s, v);
            }
            w.run = {{0, w.alive}};
        }
        b.made = true;
    }
    // Lanes end. Others that wait at a `sync` instruction don't wait for them, so they look again.
    static void end(Warp& w, u32 mask) { w.alive &= ~mask; for (auto& g : w.parked) put(w.run, g.pc, g.mask); w.parked.clear(); }
    static void put(vector<Group>& g, int pc, u32 mask) { for (auto& x : g) if (x.pc == pc) { x.mask |= mask; return; } g.push_back({pc, mask}); }

    void step(Block& b, Warp& w, Ins& i, u32 m);  // everything that isn't control
    void sync(Block& b, Warp& w, Ins& i, u32 m);
    void hand(Block& b, Warp& w, int lane, u64 at, bool over);
    void arrive(Ins& i, Block& b, Warp& w, int lane, u64 at, int count, i64 bytes);
    void late(Ins& i, Block& b, Warp& w, int lane, u64 bar, u64 to, u64 from, u64 n, bool in = true);
    void land(Ins& i, Block& b, Warp& w, u64 bar);

    // Runs a warp until all its lanes wait or have ended, or for `quantum` instructions. Says if it could go on.
    bool warp(Block& b, Warp& w, u64 quantum, u64& used) {
        while (!w.run.empty()) {
            size_t at = 0; for (size_t q = 1; q < w.run.size(); ++q) if (w.run[q].pc < w.run[at].pc) at = q;
            if (w.turn) at = 0;  // After lanes looked in vain, those go on that have waited for their turn the longest. They may be what the others wait for.
            Group c = w.run[at]; w.run.erase(w.run.begin() + at); int next = INT32_MAX; if (!w.turn) for (auto& x : w.run) next = std::min(next, x.pc);
            for (;;) {
                if (c.pc >= next) { put(w.run, c.pc, c.mask); break; }
                if (used >= quantum) { put(w.run, c.pc, c.mask); ++w.turn; return true; }
                if (size_t(c.pc) >= p.code.size()) { leave(w, c.mask); end(w, c.mask); break; }
                Ins& i = p.code[c.pc]; u32 m = c.mask; ++used;
                if (i.guard >= 0) { u32 t = 0; const u64* g = &w.r[size_t(i.guard) * 32]; for (int l = 0; l < 32; ++l) t |= u32((g[l] & 1) ^ i.gneg) << l; m &= t; }
                if (i.op == O_BRA) { i.hits.store(1, std::memory_order_relaxed); u32 stay = c.mask & ~m; if (!m) { ++c.pc; continue; } if (!stay) { if (i.target < c.pc && w.turn) { put(w.run, i.target, m); w.turn = 0; break; } c.pc = i.target; continue; } put(w.run, c.pc + 1, stay); put(w.run, i.target, m); break; }
                if (!m) { ++c.pc; continue; }
                i.hits.store(1, std::memory_order_relaxed);
                if (i.op == O_BRX) { u32 stay = c.mask & ~m; if (stay) put(w.run, c.pc + 1, stay); for (u32 x = m; x; x &= x - 1) { int l = __builtin_ctz(x); u64 v = u32(w.r[size_t(i.s[0]) * 32 + l]); if (v >= i.targets.size()) bad(i, b, w, l, "no such branch"); put(w.run, i.targets[v], 1u << l); } break; }
                if (i.op == O_RET) { leave(w, m); end(w, m); if (c.mask & ~m) { c.mask &= ~m; ++c.pc; continue; } progress = true; break; }
                if (i.op == O_TRAP) bad(i, b, w, __builtin_ctz(m), "trap");
                if (i.op == O_BAR || i.op == O_BARRED) { if (c.mask & ~m) put(w.run, c.pc + 1, c.mask & ~m); put(w.barred, c.pc + 1, m); if (i.op == O_BARRED) w.reds.push_back({&i, m}); break; }
                if (i.op == O_YIELD) { put(w.run, c.pc + 1, c.mask); used += 200; if (used >= quantum) { ++w.turn; return true; } break; }
                if (i.sync) {
                    u32 all = m; for (size_t q = 0; q < w.parked.size();) if (w.parked[q].pc == c.pc) { all |= w.parked[q].mask; w.parked.erase(w.parked.begin() + q); } else ++q;
                    // Lanes go on together with those that have the same member mask, once all of these are there.
                    const int at = i.op == O_SHFLSYNC ? 3 : i.op == O_WARPBAR ? 0 : i.op == O_VOTE || i.op == O_REDUX || i.op == O_MATCH ? 1 : -1; u32 gone = 0;
                    auto mask = [&](int l) { return at < 0 ? ~0u : u32(w.r[size_t(i.s[at]) * 32 + l]); };
                    for (u32 left = all; left;) {
                        u32 want = mask(__builtin_ctz(left)), same = 0; for (u32 x = left; x; x &= x - 1) if (mask(__builtin_ctz(x)) == want) same |= x & -x;
                        left &= ~same;
                        if (want & ~w.alive && i.op != O_WARPBAR) note("an ended lane is in the mask of `" + i.text.substr(0, 90) + "`");
                        if ((want & w.alive) & ~same) continue;
                        sync(b, w, i, same); if (flip == int(&i - p.code.data())) damage(w, i, same); gone |= same;
                    }
                    if (all & ~gone) put(w.parked, c.pc, all & ~gone);
                    c.mask = (c.mask & ~m) | gone; if (!c.mask) break;
                    ++c.pc; continue;
                }
                step(b, w, i, m); if (flip == int(&i - p.code.data())) damage(w, i, m); ++c.pc;
                // A look at a barrier of a copy that isn't ready takes long, so that a warp doesn't look thousands of times in its turn.
                if (i.op == O_MBAR && i.sub == 4) { u64 ready = 0; for (u32 x = m; x; x &= x - 1) ready |= w.r[size_t(i.d[0]) * 32 + __builtin_ctz(x)]; if (!(ready & 1)) used += 40000; }
            }
        }
        return false;
    }
    // Spoils a result: a low bit, and one that a float can't hide.
    void damage(Warp& w, const Ins& i, u32 m) {
        u64 by = i.t == PRED || i.op == O_SETP || i.op == O_VOTE || i.op == O_BARRED ? 1 : i.dw == 8 ? 1ull << 52 | 1 : i.dw == 4 ? 1u << 23 | 1 : 1u << 7 | 1;
        if (!i.d.empty()) for (u32 x = m; x; x &= x - 1) w.r[size_t(i.d[0]) * 32 + __builtin_ctz(x)] ^= by;
    }

    // The warps `who` have passed a barrier together: each now knows what any of them knew, and all that they did before.
    void together(Block& b, u64 who, bool weaker = false) {
        if (races && !weaker) { vector<std::pair<Warp*, u32>> all; bool every = true; for (auto& w : b.warps) if (w.alive) { if (who >> w.id & 1) all.push_back({&w, w.alive}); else every = false; } join(all); if (every) ++b.era; }
        for (auto& w : b.warps) if (who >> w.id & 1) w.turn = 0;
        progress = true;
    }
    // Lets lanes go that wait at a barrier for which enough have come: all that haven't ended, or as many threads as it names.
    // A barrier that names a number counts whole warps, and the others of the block don't matter to it.
    bool release(Block& b) {
        int alive = 0, bar = 0, count[16] = {}, want[16] = {}; bool some = false;
        auto named = [&](const Warp& w, const Group& g) { const Ins& i = p.code[g.pc - 1]; if (i.op != O_BAR || i.s.size() < 2) return -1; int l = __builtin_ctz(g.mask), id = int(w.r[size_t(i.s[0]) * 32 + l] & 15); want[id] = int(u32(w.r[size_t(i.s[1]) * 32 + l])); return id; };
        for (auto& w : b.warps) {
            u32 at[16] = {}; alive += __builtin_popcount(w.alive);
            for (auto& g : w.barred) { int id = named(w, g); if (id < 0) bar += __builtin_popcount(g.mask); else at[id] |= g.mask; }
            for (int id = 0; id < 16; ++id) if (at[id]) count[id] += at[id] == w.alive ? 32 : __builtin_popcount(at[id]);
        }
        for (int id = 0; id < 16; ++id) if (count[id] && count[id] >= want[id]) {
            if (count[id] > want[id]) fail("barrier " + std::to_string(id) + " waits for " + std::to_string(want[id]) + " threads, and " + std::to_string(count[id]) + " have come");
            u64 who = 0; some = true; bool weaker = false;
            for (auto& w : b.warps) for (size_t q = 0; q < w.barred.size();) if (named(w, w.barred[q]) == id) { weaker |= weak.contains(w.barred[q].pc - 1); put(w.run, w.barred[q].pc, w.barred[q].mask); w.barred.erase(w.barred.begin() + q); who |= 1ull << w.id; } else ++q;
            together(b, who, weaker);
        }
        if (!bar || bar != alive) return some;
        u32 all = 1, any = 0, yes = 0; bool red = false;
        for (auto& w : b.warps) for (auto& [i, m] : w.reds) { red = true; const u64* v = &w.r[size_t(i->s[0]) * 32]; for (u32 x = m; x; x &= x - 1) { u32 t = v[__builtin_ctz(x)] & 1; all &= t; any |= t; yes += t; } }
        u64 who = 0; bool weaker = false; for (auto& w : b.warps) for (auto& g : w.barred) weaker |= weak.contains(g.pc - 1);
        for (auto& w : b.warps) { if (red) for (auto& [i, m] : w.reds) for (u32 x = m; x; x &= x - 1) w.r[size_t(i->d[0]) * 32 + __builtin_ctz(x)] = i->sub == 0 ? all : i->sub == 1 ? any : yes; w.reds.clear(); for (auto& g : w.barred) put(w.run, g.pc, g.mask); w.barred.clear(); if (w.alive) who |= 1ull << w.id; }
        together(b, who, weaker); return true;
    }
    // Where the lanes of a block are.
    string where(const Block& b) const {
        string at;
        for (auto& w : b.warps) {
            char s[80]; auto one = [&](const Group& g, const char* how, int pc) { snprintf(s, sizeof s, "\n  warp %d lanes %08x %s `", w.id, g.mask, how); at += s + p.code[pc].text.substr(0, 120) + "` (instruction " + std::to_string(pc) + ")"; };
            for (auto& g : w.run) one(g, "before", g.pc); for (auto& g : w.parked) one(g, "at", g.pc); for (auto& g : w.barred) one(g, "at", g.pc - 1); if (at.size() > 2500) break;
        }
        return at;
    }
    // Runs a block for a while. True when it has ended.
    bool run_block(Block& b, u64 quantum, u64& used) {
        u64 start = used;
        for (;;) {
            bool spins = false, any = false;
            for (auto& w : b.warps) { if (stop) return true; if (w.run.empty()) continue; any = true; u64 u = 0; if (warp(b, w, brief ? 5000 : 200000, u)) spins = true; used += u; }
            int alive = 0; for (auto& w : b.warps) alive += __builtin_popcount(w.alive);
            if (!alive) return true;
            if (release(b)) { if (used - start >= quantum) return false; continue; }
            if (!any || !spins) {
                bool runnable = false; for (auto& w : b.warps) runnable |= !w.run.empty(); if (runnable) continue;
                fail("lanes wait for each other" + where(b));
            }
            if (used - start >= quantum) return false;
        }
    }
    void go() {
        int total = only.empty() ? grid[0] * grid[1] * grid[2] : int(only.size()); std::atomic<int> next{0}; std::deque<std::unique_ptr<Block>> later; std::atomic<int> left{total};
        auto work = [&] {
            try {
                while (left > 0 && !stop) {
                    std::unique_ptr<Block> b; int n = next++;
                    if (n < total) { b = std::make_unique<Block>(); n = reverse ? total - 1 - n : n; make(*b, only.empty() ? n : only[n]); }
                    else { std::lock_guard<std::mutex> g(lock); if (!later.empty()) { b = std::move(later.front()); later.pop_front(); } }
                    if (!b) { std::this_thread::yield(); continue; }
                    u64 used = 0; const u64 turn = brief ? 40000 : 3000000; bool ended = run_block(*b, limit ? std::min(turn, limit) : turn, used); u64 sum = done_ins += used;
                    if (limit && sum > limit) fail("no end after " + std::to_string(sum) + " instructions of a warp" + (ended ? "" : where(*b)));
                    if (ended) --left; else { std::lock_guard<std::mutex> g(lock); later.push_back(std::move(b)); }
                }
            } catch (std::exception& e) { std::lock_guard<std::mutex> g(lock); if (error.empty()) error = e.what(); stop = true; }
        };
        vector<std::thread> t; for (int q = 1; q < std::min(jobs, total); ++q) t.emplace_back(work); work(); for (auto& x : t) x.join();
    }
};

thread_local bool Run::quiet = false;

#define LANES(...) do { if (m == ~0u) { for (int l = 0; l < 32; ++l) { __VA_ARGS__; } } else for (u32 x_ = m; x_; x_ &= x_ - 1) { int l = __builtin_ctz(x_); __VA_ARGS__; } } while (0)
#define S(k) (&w.r[size_t(i.s[k]) * 32])
#define D(k) (&w.r[size_t(i.d[k]) * 32])

template <class V> static bool compare(int c, V a, V b) {
    if constexpr (std::is_floating_point_v<V>) {
        bool un = a != a || b != b;
        switch (c) { case EQ: return a == b; case NE: return !un && a != b; case LT: return a < b; case LE: return a <= b; case GT: return a > b; case GE: return a >= b;
            case EQU: return un || a == b; case NEU: return un || a != b; case LTU: return un || a < b; case LEU: return un || a <= b; case GTU: return un || a > b; case GEU: return un || a >= b; case NUM: return !un; default: return un; }
    }
    switch (c) { case EQ: return a == b; case NE: return a != b; case LT: return a < b; case LE: return a <= b; case GT: return a > b; default: return a >= b; }
}
static float fmin_(float a, float b) { if (a != a) return b; if (b != b) return a; if (a == 0 && b == 0) return std::signbit(a) ? a : b; return a < b ? a : b; }
static float fmax_(float a, float b) { if (a != a) return b; if (b != b) return a; if (a == 0 && b == 0) return std::signbit(a) ? b : a; return a > b ? a : b; }
static double dmin_(double a, double b) { if (a != a) return b; if (b != b) return a; if (a == 0 && b == 0) return std::signbit(a) ? a : b; return a < b ? a : b; }
static double dmax_(double a, double b) { if (a != a) return b; if (b != b) return a; if (a == 0 && b == 0) return std::signbit(a) ? b : a; return a > b ? a : b; }
static u64 mask_of(int n) { return n >= 8 ? ~0ull : (1ull << (8 * n)) - 1; }
static i64 sx(u64 v, int n) { int k = 64 - 8 * n; return i64(v << k) >> k; }
static u64 as_int(double v, T t, Rnd r) {
    if (v != v) return t == S64 || t == U64 ? 1ull << 63 : 0;
    double x = round_to_int(v, r);
    switch (t) {
        case S8: return u64(i64(std::clamp(x, -128.0, 127.0))); case S16: return u64(i64(std::clamp(x, -32768.0, 32767.0)));
        case S32: return u32(i32(std::clamp(x, -2147483648.0, 2147483647.0))); case U8: return u64(std::clamp(x, 0.0, 255.0)); case U16: return u64(std::clamp(x, 0.0, 65535.0)); case U32: return u64(std::clamp(x, 0.0, 4294967295.0));
        case S64: return x >= 0x1p63 ? u64(INT64_MAX) : x < -0x1p63 ? 1ull << 63 : u64(i64(x)); case U64: return x >= 0x1p64 ? ~0ull : x < 0 ? 0 : u64(x);
        default: fail("cvt to int");
    }
}
static bool pair(T t) { return t == F16X2 || t == BF16X2; }

// Looks at a sum of the product of `x` and `y` and of `z`. It is the same one if the factors are swapped, or if all signs are.
template <class V> void Run::compare_sum(Ins& i, u32 m, const u64* x, const u64* y, u8 minus, const u64* z, bool less, const u64* made, bool ask) {
    auto as = [&](u64 v) { V o; if constexpr (sizeof(V) == 4) { o = f(v); if (i.ftz) o = flush(o); } else o = g(v); return o; }; Rounding r(RN);
    LANES(V p = as(x[l]), q = as(y[l]), o = as(z[l]); bool neg = (std::signbit(p) != std::signbit(q)) != bool(minus); if (less) o = -o;
          p = std::fabs(p); q = std::fabs(q); if (p > q) std::swap(p, q); if (neg) o = -o;
          V one = fma_(p, q, o), two = add_(mul_(p, q), o); if (of(one) == of(two) || !std::isfinite(two)) continue;
          i.rounded.fetch_add(1, std::memory_order_relaxed); if (trace->mode == 1 && !ask && !trace->named) continue;
          u64 key = Trace::mix(of(p) + sizeof(V)); key = Trace::mix(key ^ of(q)); key = Trace::mix(key ^ of(o)); u64 got = of(as(made[l]) == 0 ? V(0) : neg ? -as(made[l]) : as(made[l]));
          if (trace->mode == 1) { std::lock_guard<std::mutex> a(trace->lock); if (trace->sums.size() < Trace::MOST) trace->sums[key]; continue; }
          auto it = trace->sums.find(key); if (it == trace->sums.end()) continue;
          std::lock_guard<std::mutex> a(trace->lock); int n = int(&i - this->p.code.data()); bool had = false; for (auto& q : it->second) had |= q.program == &this->p && q.ins == n && q.result == got; if (!had) it->second.push_back({module, &this->p, n, got}));
}
void Run::step(Block& b, Warp& w, Ins& i, u32 m) {
    const bool sum = (i.op == O_ADD || i.op == O_SUB) && (i.ways[0].keep >= 0 || i.ways[1].keep >= 0);
    if (!trace || (i.t != F32 && i.t != F64 && i.t != F32X2) || !(sum || (i.op == O_FMA && i.rnd == RN && !i.sat))) return act(b, w, i, m);
    vector<u64> in(i.s.size() * 32), kept; for (size_t k = 0; k < i.s.size(); ++k) memcpy(&in[k * 32], S(k), 256);  // the result may take the place of one
    if (sum) { kept.resize(128); for (int k = 0; k < 2; ++k) if (i.ways[k].keep >= 0) memcpy(&kept[k * 64], &w.r[size_t(i.ways[k].keep) * 32], 512); }
    if (i.t2 == F16) for (size_t l = 0; l < (sum ? 32 : 64); ++l) in[l] = of(float(small(F16, u32(in[l]))));  // these are halves
    act(b, w, i, m); vector<u64> out(D(0), D(0) + 32);
    // Two sums in one instruction are looked at one after the other.
    for (int half = 0; half < (i.t == F32X2 ? 2 : 1); ++half) {
        if (half) for (auto* its : {&in, &kept, &out}) for (u64& v : *its) v >>= 32;
        u32 others = m; auto look = [&](u32 m, const u64* x, const u64* y, u8 minus, const u64* z, bool less, bool ask) { i.t == F64 ? compare_sum<double>(i, m, x, y, minus, z, less, &out[0], ask) : compare_sum<float>(i, m, x, y, minus, z, less, &out[0], ask); };
        if (!sum) { look(m, &in[0], &in[32], 0, &in[64], false, false); continue; }
        if (i.ways[0].keep >= 0 && i.ways[1].keep >= 0 && fuse == 3 && i.way > 0) {
            // Where both products have the same factors, one sum looks like the other, but has the other sign. Only the fused one counts.
            auto size = [&](u64 v) { return i.t == F64 ? v & ~(1ull << 63) : v & 0x7FFFFFFF; }; u32 same = 0; const u64 *x = &kept[0], *y = &kept[64];
            for (int l = 0; l < 32; ++l) { u64 a = size(x[l]), b = size(x[l + 32]), c = size(y[l]), d = size(y[l + 32]); if ((a == c && b == d) || (a == d && b == c)) same |= 1u << l; }
            others = m & ~same;
        }
        for (int k = 0; k < 2; ++k) if (i.ways[k].keep >= 0) look(k == i.way - 1 ? m : others, &kept[k * 64], &kept[k * 64 + 32], i.ways[k].sign, &in[(1 - k) * 32], k == 0 && i.op == O_SUB, i.ways[k].open && !i.ways[k].exact);
    }
}
void Run::act(Block& b, Warp& w, Ins& i, u32 m) {
    const T t = i.t; const int n = bytes_of(t); const u64 mk = mask_of(n); const bool sg = is_signed(t);
#define FLOAT2(fn32, fn64) { const u64 *a = S(0), *c = S(1); u64* d = D(0); if (t == F32) { Rounding r(i.rnd); LANES(float x = f(a[l]), y = f(c[l]); if (i.ftz) x = flush(x), y = flush(y); float z = fn32(x, y); if (i.ftz) z = flush(z); if (i.sat) z = fmin_(fmax_(z, 0.0f), 1.0f); d[l] = of(z)); } \
        else if (t == F64) { Rounding r(i.rnd); LANES(d[l] = of(fn64(g(a[l]), g(c[l])))); } \
        else if (t == F32X2) LANES(d[l] = of(fn32(f(a[l]), f(c[l]))) | of(fn32(f(a[l] >> 32), f(c[l] >> 32))) << 32); \
        else if (pair(t)) LANES(d[l] = shrink(t, fn64(small(t, u32(a[l])), small(t, u32(c[l]))), i.rnd, false) | u64(shrink(t, fn64(small(t, u32(a[l] >> 16)), small(t, u32(c[l] >> 16))), i.rnd, false)) << 16); \
        else LANES(d[l] = shrink(t, fn64(small(t, u32(a[l])), small(t, u32(c[l]))), i.rnd, false)); return; }
    const bool fl = is_float(t) || pair(t) || t == F32X2;
    if (fuse && i.op == O_MUL && i.keep >= 0) { const u64 *a = S(0), *c = S(1); u64 *x = &w.r[size_t(i.keep) * 32], *y = x + 32; LANES(x[l] = a[l]; y[l] = c[l]); }
    if (fuse == 3 ? i.way > 0 : fuse && i.op != O_MUL && (i.ways[0].open || i.ways[1].open)) {
        const int k = fuse == 3 ? i.way - 1 : i.ways[fuse - 1].open ? fuse - 1 : 2 - fuse; const u64 *x = &w.r[size_t(i.ways[k].keep) * 32], *y = x + 32, *z = S(1 - k); u64* d = D(0); Rounding r(RN);
        const u64 bit = t == F32 ? 1ull << 31 : t == F64 ? 1ull << 63 : 1ull << 63 | 1ull << 31, minus = i.ways[k].sign ? bit : 0, less = k == 0 && i.op == O_SUB ? bit : 0;
        if (t == F32) LANES(float q = f(x[l] ^ minus), u = f(y[l]), v = f(z[l] ^ less); if (i.ftz) q = flush(q), u = flush(u), v = flush(v); float o = fma_(q, u, v); d[l] = of(i.ftz ? flush(o) : o));
        else if (t == F64) LANES(d[l] = of(fma_(g(x[l] ^ minus), g(y[l]), g(z[l] ^ less))));
        else LANES(u64 q = x[l] ^ minus, v = z[l] ^ less; d[l] = of(fma_(f(q), f(y[l]), f(v))) | of(fma_(f(q >> 32), f(y[l] >> 32), f(v >> 32))) << 32);
        return;
    }
    switch (i.op) {
        case O_NOP: return;
        case O_FENCE: if (races && !weaker(i)) LANES(fence(b, w, l, i.reach, i.sem == 7)); return;
        case O_NEXT: goes.store(true, std::memory_order_relaxed); return;
        case O_BEFORE: w.waited |= m; waits.store(true, std::memory_order_relaxed); return;
        case O_PREFETCH: { const u64 *a = &w.r[size_t(i.extra[0]) * 32], *c = S(0); LANES(hint(a[l] + u64(i.off), c[l])); return; }
        case O_MOV: {
            if (i.sub == 2) { const u64* a = S(0); for (int k = 0; k < 2; ++k) { u64* d = D(k); LANES(d[l] = a[32 * k + l]); } return; }
            if (i.sub == 3) { u64* d = D(0); const u64 *a = S(0), *c = S(1); LANES(u64 x = a[l], y = c[l]; d[l] = x; d[32 + l] = y); return; }
            if (i.sub == 1) {
                int sw = i.extra[0] * 8;
                if (i.d.size() == 1) { u64* d = D(0); LANES(u64 v = 0; for (size_t k = 0; k < i.s.size(); ++k) v |= (S(k)[l] & (sw == 64 ? ~0ull : (1ull << sw) - 1)) << (sw * k); d[l] = v); }
                else { int dw = i.dw * 8; const u64* a = S(0); LANES(u64 v = a[l]; for (size_t k = 0; k < i.d.size(); ++k) D(k)[l] = (v >> (dw * k)) & ((1ull << dw) - 1)); }
                return;
            }
            const u64* a = S(0); u64* d = D(0); if (t == B128) { LANES(d[l] = a[l]; d[32 + l] = a[32 + l]); return; } const u64 k = mask_of(i.dw); if (t == PRED) LANES(d[l] = a[l] & 1); else LANES(d[l] = a[l] & k & mk); return; }
        case O_ADD:
            if (t == F32 && i.t2 == F16) {
                const u64 *a = S(0), *c = S(1); u64* d = D(0); Rounding r(i.rnd);
                LANES(d[l] = of(add_<float>(float(small(F16, u32(a[l]))), f(c[l])))); return;
            }
            if (fl) FLOAT2(add_<float>, add_<double>) { const u64 *a = S(0), *c = S(1); u64* d = D(0); if (i.sat && t == S32) LANES(d[l] = u32(i32(std::clamp<i64>(i64(i32(a[l])) + i32(c[l]), INT32_MIN, INT32_MAX)))); else LANES(d[l] = (a[l] + c[l]) & mk); return; }
        case O_SUB: if (fl) FLOAT2(sub_<float>, sub_<double>) { const u64 *a = S(0), *c = S(1); u64* d = D(0); LANES(d[l] = (a[l] - c[l]) & mk); return; }
        case O_MUL: if (fl) FLOAT2(mul_<float>, mul_<double>) { const u64 *a = S(0), *c = S(1); u64* d = D(0); LANES(d[l] = (a[l] * c[l]) & mk); return; }
        case O_DIV: if (fl) FLOAT2(div_<float>, div_<double>) { const u64 *a = S(0), *c = S(1); u64* d = D(0); if (sg) LANES(i64 x = sx(a[l], n), y = sx(c[l], n); d[l] = (y == 0 ? ~0ull : y == -1 ? 0 - u64(x) : u64(x / y)) & mk); else LANES(u64 x = a[l] & mk, y = c[l] & mk; d[l] = (y ? x / y : ~0ull) & mk); return; }
        case O_REM: { const u64 *a = S(0), *c = S(1); u64* d = D(0); if (sg) LANES(i64 x = sx(a[l], n), y = sx(c[l], n); d[l] = u64(y == 0 ? x : y == -1 ? 0 : x % y) & mk); else LANES(u64 x = a[l] & mk, y = c[l] & mk; d[l] = y ? x % y : x); return; }
        case O_CARRY: { const u64 *a = S(0), *c = S(1), *e = i.sub ? S(2) : nullptr; u64* d = D(0);
            LANES(u64 x = a[l] & mk, y = c[l] & mk; if (i.sub) { x = i.sub == 1 ? u64(u128(x) * y) & mk : sg ? u64((__int128(sx(x, n)) * sx(y, n)) >> (8 * n)) & mk : u64((u128(x) * y) >> (8 * n)) & mk; y = e[l] & mk; }
                  u128 sum = u128(x) + y + (i.bop & 1 ? w.carry >> l & 1 : 0); d[l] = u64(sum) & mk; if (i.bop & 2) w.carry = (w.carry & ~(1u << l)) | u32(sum >> (8 * n) & 1) << l); return; }
        case O_MULHI: case O_MADHI: { const u64 *a = S(0), *c = S(1); u64* d = D(0); if (sg) LANES(d[l] = u64((__int128(sx(a[l], n)) * sx(c[l], n)) >> (8 * n)) & mk); else LANES(d[l] = u64((u128(a[l] & mk) * (c[l] & mk)) >> (8 * n)) & mk); if (i.op == O_MADHI) { const u64* e = S(2); LANES(d[l] = (d[l] + e[l]) & mk); } return; }
        case O_MULWIDE: case O_MADWIDE: { const u64 *a = S(0), *c = S(1); u64* d = D(0); const u64 k = mask_of(2 * n); const u64* e = i.op == O_MADWIDE ? S(2) : nullptr; if (sg) LANES(u64 v = u64(sx(a[l], n) * sx(c[l], n)); d[l] = (v + (e ? e[l] : 0)) & k); else LANES(u64 v = (a[l] & mk) * (c[l] & mk); d[l] = (v + (e ? e[l] : 0)) & k); return; }
        case O_MAD: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); LANES(d[l] = (a[l] * c[l] + e[l]) & mk); return; }
        case O_FMA: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); Rounding r(i.rnd);
            if (i.t2 == F16) { LANES(d[l] = of(fma_(float(small(F16, u32(a[l]))), float(small(F16, u32(c[l]))), f(e[l])))); return; }
            if (t == F32) LANES(float x = f(a[l]), y = f(c[l]), z = f(e[l]); if (i.ftz) x = flush(x), y = flush(y), z = flush(z); float v = fma_(x, y, z); if (i.ftz) v = flush(v); if (i.sat) v = fmin_(fmax_(v, 0.0f), 1.0f); d[l] = of(v)); else if (t == F64) LANES(d[l] = of(fma_(g(a[l]), g(c[l]), g(e[l]))));
            else if (t == F32X2) LANES(d[l] = of(fma_(f(a[l]), f(c[l]), f(e[l]))) | of(fma_(f(a[l] >> 32), f(c[l] >> 32), f(e[l] >> 32))) << 32);
            else LANES(u64 v = 0; for (int k = 0; k < (pair(t) ? 32 : 16); k += 16) v |= u64(shrink(t, small(t, u32(a[l] >> k)) * small(t, u32(c[l] >> k)) + small(t, u32(e[l] >> k)), i.rnd, false)) << k; d[l] = v); return; }
        case O_NEG: { const u64* a = S(0); u64* d = D(0); if (t == F32) LANES(d[l] = u32(a[l]) ^ 0x80000000u); else if (t == F64) LANES(d[l] = a[l] ^ (1ull << 63)); else if (pair(t)) LANES(d[l] = u32(a[l]) ^ 0x80008000u); else if (t == F16 || t == BF16) LANES(d[l] = (a[l] ^ 0x8000) & 0xFFFF); else LANES(d[l] = (0 - a[l]) & mk); return; }
        case O_ABS: { const u64* a = S(0); u64* d = D(0); if (t == F32) LANES(d[l] = u32(a[l]) & 0x7FFFFFFFu); else if (t == F64) LANES(d[l] = a[l] & ~(1ull << 63)); else if (pair(t)) LANES(d[l] = u32(a[l]) & 0x7FFF7FFFu); else if (t == F16 || t == BF16) LANES(d[l] = a[l] & 0x7FFF); else LANES(i64 v = sx(a[l], n); d[l] = u64(v < 0 ? -v : v) & mk); return; }
        case O_MIN: case O_MAX: { bool mn = i.op == O_MIN;
            if (t == F32 && i.s.size() == 3) {
                const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0);
                LANES(float x = f(a[l]), y = f(c[l]), z = f(e[l]);
                      if (i.ftz) x = flush(x), y = flush(y), z = flush(z);
                      d[l] = of(mn ? fmin_(fmin_(x, y), z) : fmax_(fmax_(x, y), z)));
                return;
            }
            if (fl) { if (mn) FLOAT2(fmin_, dmin_) else FLOAT2(fmax_, dmax_) } const u64 *a = S(0), *c = S(1); u64* d = D(0);
            if (sg) LANES(i64 x = sx(a[l], n), y = sx(c[l], n); i64 v = mn ? std::min(x, y) : std::max(x, y); if (i.sub && v < 0) v = 0; d[l] = u64(v) & mk); else LANES(u64 x = a[l] & mk, y = c[l] & mk; d[l] = mn ? std::min(x, y) : std::max(x, y)); return; }
        case O_AND: { const u64 *a = S(0), *c = S(1); u64* d = D(0); const u64 k = t == PRED ? 1 : mk; LANES(d[l] = a[l] & c[l] & k); return; }
        case O_OR: { const u64 *a = S(0), *c = S(1); u64* d = D(0); const u64 k = t == PRED ? 1 : mk; LANES(d[l] = (a[l] | c[l]) & k); return; }
        case O_XOR: { const u64 *a = S(0), *c = S(1); u64* d = D(0); const u64 k = t == PRED ? 1 : mk; LANES(d[l] = (a[l] ^ c[l]) & k); return; }
        case O_NOT: { const u64* a = S(0); u64* d = D(0); const u64 k = t == PRED ? 1 : mk; LANES(d[l] = ~a[l] & k); return; }
        case O_CNOT: { const u64* a = S(0); u64* d = D(0); LANES(d[l] = (a[l] & mk) == 0); return; }
        case O_SHL: { const u64 *a = S(0), *c = S(1); u64* d = D(0); LANES(u32 k = u32(c[l]); d[l] = k >= u32(8 * n) ? 0 : (a[l] << k) & mk); return; }
        case O_SHR: { const u64 *a = S(0), *c = S(1); u64* d = D(0); if (sg) LANES(u32 k = std::min<u32>(u32(c[l]), 8 * n - 1); d[l] = u64(sx(a[l], n) >> k) & mk); else LANES(u32 k = u32(c[l]); d[l] = k >= u32(8 * n) ? 0 : (a[l] & mk) >> k); return; }
        case O_SHFL: case O_SHFR: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); LANES(u64 v = (c[l] << 32) | u32(a[l]); u32 k = i.sub ? u32(e[l]) & 31 : std::min<u32>(u32(e[l]), 32); d[l] = u32(i.op == O_SHFL ? (v << k) >> 32 : v >> k)); return; }
        case O_PRMT: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); LANES(u64 v = u32(a[l]) | c[l] << 32; u32 k = u32(e[l]), o = 0; for (int q = 0; q < 4; ++q) { u32 z = (k >> (4 * q)) & 15; u32 x = u32(v >> (8 * (z & 7))) & 255; if (z & 8) x = x & 128 ? 255 : 0; o |= x << (8 * q); } d[l] = o); return; }
        case O_BFE: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); LANES(u32 pos = u32(c[l]) & 255, len = u32(e[l]) & 255; int bits = 8 * n; u64 x = a[l] & mk; if (len == 0) { d[l] = 0; } else { u64 v = pos >= u32(bits) ? (sg && (x >> (bits - 1) & 1) ? ~0ull : 0) : (sg ? u64(sx(x, n) >> pos) : x >> pos); if (len < 64) { u64 k = (1ull << len) - 1; if (sg && int(pos + len) <= bits && len < 64) v = u64(i64(v << (64 - len)) >> (64 - len)); else if (!sg) v &= k; } d[l] = v & mk; }); return; }
        case O_BFI: { const u64 *a = S(0), *c = S(1), *e = S(2), *h = S(3); u64* d = D(0); LANES(u32 pos = u32(e[l]) & 255, len = u32(h[l]) & 255; u64 k = pos >= u32(8 * n) ? 0 : (len >= 64 ? ~0ull : (1ull << len) - 1) << pos & mk; d[l] = ((c[l] & ~k) | (pos < 64 ? a[l] << pos & k : 0)) & mk); return; }
        case O_BFIND: { const u64* a = S(0); u64* d = D(0); LANES(u64 x = a[l] & mk; if (sg && sx(x, n) < 0) x = ~x & mk; int v = x ? 63 - __builtin_clzll(x) : -1; if (i.sub && v >= 0) v = 8 * n - 1 - v; d[l] = u32(v)); return; }
        case O_BREV: { const u64* a = S(0); u64* d = D(0); LANES(u64 x = a[l] & mk, v = 0; for (int q = 0; q < 8 * n; ++q) if (x >> q & 1) v |= 1ull << (8 * n - 1 - q); d[l] = v); return; }
        case O_POPC: { const u64* a = S(0); u64* d = D(0); LANES(d[l] = __builtin_popcountll(a[l] & mk)); return; }
        case O_CLZ: { const u64* a = S(0); u64* d = D(0); LANES(u64 x = a[l] & mk; d[l] = x ? __builtin_clzll(x) - (64 - 8 * n) : 8 * n); return; }
        case O_LOP3: { const u64 *a = S(0), *c = S(1), *e = S(2), *h = S(3); u64* d = D(0); LANES(u32 lut = u32(h[l]), v = 0; u32 x = u32(a[l]), y = u32(c[l]), z = u32(e[l]); if (lut & 1) v |= ~x & ~y & ~z; if (lut & 2) v |= ~x & ~y & z; if (lut & 4) v |= ~x & y & ~z; if (lut & 8) v |= ~x & y & z; if (lut & 16) v |= x & ~y & ~z; if (lut & 32) v |= x & ~y & z; if (lut & 64) v |= x & y & ~z; if (lut & 128) v |= x & y & z; d[l] = v); return; }
        case O_SAD: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); LANES(u64 v = sg ? u64(std::llabs(sx(a[l], n) - sx(c[l], n))) : (a[l] & mk) > (c[l] & mk) ? (a[l] & mk) - (c[l] & mk) : (c[l] & mk) - (a[l] & mk); d[l] = (v + e[l]) & mk); return; }
#define FLOAT1(e32, e64) { const u64* a = S(0); u64* d = D(0); Rounding r(i.rnd); if (t == F64) LANES(double x = g(a[l]); d[l] = of(double(e64))); else LANES(float x = f(a[l]); if (i.ftz) x = flush(x); float z = (e32); if (i.ftz) z = flush(z); d[l] = of(z)); return; }
        case O_SQRT: FLOAT1(sqrt_(x), sqrt_(x))
        case O_RCP: if (i.sub && t == F64) { const u64* a = S(0); u64* d = D(0); LANES(u64 v = of(1.0 / g(a[l])); d[l] = v & 0xFFFFFFFF00000000ull); return; } FLOAT1(div_(1.0f, x), div_(1.0, x))
        case O_RSQRT: if (t == F64) { const u64* a = S(0); u64* d = D(0); LANES(u64 v = of(1.0 / std::sqrt(g(a[l]))); d[l] = v & 0xFFFFFFFF00000000ull); return; } FLOAT1(float(1.0 / std::sqrt(double(x))), 1.0 / std::sqrt(x))
        case O_EX2: FLOAT1(float(std::exp2(double(x))), std::exp2(x))
        case O_LG2: FLOAT1(float(std::log2(double(x))), std::log2(x))
        case O_SIN: FLOAT1(float(std::sin(double(x))), std::sin(x))
        case O_COS: FLOAT1(float(std::cos(double(x))), std::cos(x))
        case O_TANH: FLOAT1(float(std::tanh(double(x))), std::tanh(x))
        case O_COPYSIGN: { const u64 *a = S(0), *c = S(1); u64* d = D(0); const u64 k = 1ull << (8 * n - 1); LANES(d[l] = ((c[l] & ~k) | (a[l] & k)) & mk); return; }
        case O_TESTP: { const u64* a = S(0); u64* d = D(0); LANES(double x = t == F64 ? g(a[l]) : f(a[l]); bool nm = t == F64 ? std::isnormal(x) : std::isnormal(f(a[l])); bool v = i.sub == 0 ? std::isfinite(x) : i.sub == 1 ? std::isinf(x) : i.sub == 2 ? x == x : i.sub == 3 ? x != x : i.sub == 4 ? nm : (std::isfinite(x) && x != 0 && !nm); d[l] = v); return; }
        case O_DP4A: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); bool sa = i.t2 == S32, sb = t == S32; LANES(i64 v = 0; for (int q = 0; q < 32; q += 8) { i64 x = sa ? i64(i8(a[l] >> q)) : i64(u8(a[l] >> q)); i64 y = sb ? i64(i8(c[l] >> q)) : i64(u8(c[l] >> q)); v += x * y; } d[l] = u32(v + i64(e[l]))); return; }
        case O_CVT: {
            const T s = i.t2; const u64* a = S(0); u64* d = D(0); const u64 dk = mask_of(i.dw); const int sn = bytes_of(s); const bool ds = is_signed(t), ss = is_signed(s); const u64 sk = mask_of(sn);
            bool tiny2 = t == E4M3X2 || t == E5M2X2 || t == E2M1X2 || t == E2M3X2 || t == E3M2X2 || t == UE8M0X2 || t == F16X2 || t == BF16X2;
            if (tiny2) {
                int wd = width(t); bool from2 = s != F32;
                if (from2) { int ws = width(s); double by = 1; const u64* e = i.s.size() > 1 ? S(1) : nullptr; LANES(u64 v = a[l]; u64 o = 0; for (int q = 0; q < 2; ++q) { by = i.bop && e ? small(UE8M0, u32(e[l]) & 255) : 1.0; o |= u64(shrink(t, small(s, u32(v >> (ws * q))) * by, i.rnd, i.sub)) << (wd * q); } d[l] = o); }
                else { const u64* c = S(1); LANES(d[l] = u64(shrink(t, double(f(a[l])), i.rnd, i.sub)) << wd | shrink(t, double(f(c[l])), i.rnd, i.sub)); }
                return;
            }
            if (is_float(s)) {
                if (is_float(t)) {
                    if (s == F32 && t == F32) { LANES(float x = f(a[l]); if (i.ftz) x = flush(x); if (i.integral) x = float(round_to_int(x, i.rnd)); if (i.sat) x = x != x ? 0.0f : std::min(std::max(x, 0.0f), 1.0f); d[l] = of(x)); return; }
                    LANES(double x = s == F64 ? g(a[l]) : s == F32 ? double(f(a[l])) : small(s, u32(a[l])); if (i.integral) x = round_to_int(x, i.rnd); if (i.sat) x = x != x ? 0.0 : std::clamp(x, 0.0, 1.0);
                          if (t == F64) d[l] = of(x); else if (t == F32) { Rounding r(i.rnd); float y = to_<float>(x); if (i.ftz) y = flush(y); d[l] = of(y); } else d[l] = shrink(t, x, i.rnd, false));
                    return;
                }
                LANES(double x = s == F64 ? g(a[l]) : s == F32 ? double(i.ftz ? flush(f(a[l])) : f(a[l])) : small(s, u32(a[l])); d[l] = as_int(x, t, i.rnd) & dk); return;
            }
            if (is_float(t)) { LANES(u64 v = a[l] & sk; if (t == F64) { Rounding r(i.rnd); d[l] = of(ss ? double(sx(v, sn)) : double(v)); } else if (t == F32) { Rounding r(i.rnd); volatile float z = ss ? float(sx(v, sn)) : float(v); d[l] = of(float(z)); } else d[l] = shrink(t, ss ? double(sx(v, sn)) : double(v), i.rnd, false)); return; }
            LANES(u64 v = ss ? u64(sx(a[l], sn)) : a[l] & sk;
                  if (i.sat) { __int128 x = ss ? __int128(i64(v)) : __int128(v); __int128 lo = ds ? -(__int128(1) << (8 * n - 1)) : 0, hi = ds ? (__int128(1) << (8 * n - 1)) - 1 : (__int128(1) << (8 * n)) - 1; x = x < lo ? lo : x > hi ? hi : x; v = u64(x); }
                  v = ds ? u64(sx(v, n)) : v & mk; d[l] = v & dk);
            return; }
        case O_SETP: case O_SET: {
            const u64 *a = S(0), *c = S(1); u64 v[32]; const int q = i.sub;
            if (t == F32) LANES(float x = f(a[l]), y = f(c[l]); if (i.ftz) x = flush(x), y = flush(y); v[l] = compare(q, x, y)); else if (t == F64) LANES(v[l] = compare(q, g(a[l]), g(c[l]))); else if (t == F16 || t == BF16) LANES(v[l] = compare(q, small(t, u32(a[l])), small(t, u32(c[l]))));
            else if (sg) LANES(v[l] = compare(q, sx(a[l], n), sx(c[l], n))); else if (t == PRED) LANES(v[l] = compare(q, a[l] & 1, c[l] & 1)); else LANES(v[l] = compare(q, a[l] & mk, c[l] & mk));
            u64* d = D(0); if (i.op == O_SET) { LANES(d[l] = v[l] ? (i.t2 == F32 ? 0x3F800000u : 0xFFFFFFFFu) : 0); return; }
            if (i.bop) { const u64* e = S(2); u64 o[32]; LANES(u64 x = v[l], z = e[l] & 1; u64 y = !x; o[l] = i.bop == 1 ? y & z : i.bop == 2 ? y | z : y ^ z; v[l] = i.bop == 1 ? x & z : i.bop == 2 ? x | z : x ^ z); if (i.d.size() > 1) { u64* d1 = D(1); LANES(d1[l] = o[l]); } }
            else if (i.d.size() > 1) { u64* d1 = D(1); LANES(d1[l] = !v[l]); }
            LANES(d[l] = v[l]); return; }
        case O_SELP: { const u64 *a = S(0), *c = S(1), *e = S(2); u64* d = D(0); if (t == B128) { LANES(bool x = e[l] & 1; d[l] = x ? a[l] : c[l]; d[32 + l] = x ? a[32 + l] : c[32 + l]); return; } LANES(d[l] = (e[l] & 1 ? a[l] : c[l]) & mk); return; }
        case O_ISSPACE: { const u64* a = S(0); u64* d = D(0); u64 tag = i.sp == SHARED ? TAG_SHARED : i.sp == LOCAL ? TAG_LOCAL : i.sp == PARAM ? TAG_PARAM : 0; LANES(d[l] = (a[l] & TAG_MASK) == tag); return; }
        case O_CVTA_TO: { const u64* a = S(0); u64* d = D(0); if (i.sp == SHARED) LANES(if ((a[l] & TAG_MASK) != TAG_SHARED) bad(i, b, w, l, "not a shared address"); d[l] = a[l] & ~TAG_MASK); else if (i.sp == LOCAL) LANES(d[l] = a[l] & ~TAG_MASK); else LANES(d[l] = a[l]); return; }
        case O_CVTA_FROM: { const u64* a = S(0); u64* d = D(0); u64 tag = i.sp == SHARED ? TAG_SHARED : i.sp == LOCAL ? TAG_LOCAL : i.sp == PARAM ? TAG_PARAM : 0; LANES(d[l] = a[l] | tag); return; }
        case O_LDP: { for (size_t k = 0; k < i.d.size(); ++k) { u64 v = 0; if (i.off + (k + 1) * n > params.size()) fail("outside of the parameters: " + i.text); memcpy(&v, &params[i.off + k * n], std::min(8, n)); if (sg) v = u64(sx(v, n)) & mask_of(i.dw); u64* d = D(k); LANES(d[l] = v); } return; }
        case O_LD: {
            const u64* a = &w.r[size_t(i.extra[0]) * 32]; size_t c = i.d.size(); const u64 dk = mask_of(i.dw); std::unique_lock<std::recursive_mutex> held(order, std::defer_lock); if (races && i.soft) held.lock();
            LANES(const u8* q = mem(i, b, w, l, i.sp, a[l] + u64(i.off), u64(n) * c, false); if (n == 16) { memcpy(&D(0)[l], q, 8); memcpy(&D(0)[32 + l], q + 8, 8); }
                  else for (size_t k = 0; k < c; ++k) { u64 v = 0; if (c == 1 && n == 4) v = __atomic_load_n(reinterpret_cast<const u32*>(q), __ATOMIC_ACQUIRE); else if (c == 1 && n == 8) v = __atomic_load_n(reinterpret_cast<const u64*>(q), __ATOMIC_ACQUIRE); else memcpy(&v, q + k * n, n); D(k)[l] = sg ? u64(sx(v, n)) & dk : v; } if (held) pass(i, b, w, l, i.sp, a[l] + u64(i.off), true, false));
            return; }
        case O_ST: {
            const u64* a = &w.r[size_t(i.extra[0]) * 32]; size_t c = i.s.size(); std::unique_lock<std::recursive_mutex> held(order, std::defer_lock); if (races && i.soft) held.lock();
            if (i.bop) {  // `_` leaves what is there: st.global.v4.b64 [%rd3], {%rd1, _, _, %rd2}
                LANES(u64 at = a[l] + u64(i.off); if (at % std::min<u64>(n * c, 16)) bad(i, b, w, l, "misaligned address " + std::to_string(at));
                      for (size_t k = 0; k < c; ++k) if (!(i.bop >> k & 1)) memcpy(mem(i, b, w, l, i.sp, at + k * n, n, true), &S(k)[l], n));
                return;
            }
            LANES(u8* q = mem(i, b, w, l, i.sp, a[l] + u64(i.off), u64(n) * c, true); if (n == 16) { memcpy(q, &S(0)[l], 8); memcpy(q + 8, &S(0)[32 + l], 8); }
                  else if (c == 1 && n == 4) __atomic_store_n(reinterpret_cast<u32*>(q), u32(S(0)[l]), __ATOMIC_RELEASE); else if (c == 1 && n == 8) __atomic_store_n(reinterpret_cast<u64*>(q), S(0)[l], __ATOMIC_RELEASE); else for (size_t k = 0; k < c; ++k) memcpy(q + k * n, &S(k)[l], n); if (held) pass(i, b, w, l, i.sp, a[l] + u64(i.off), false, true));
            return; }
        case O_ATOM: {
            const u64* a = &w.r[size_t(i.extra[0]) * 32]; const u64* v = S(0); const u64* v2 = i.s.size() > 1 ? S(1) : nullptr; std::unique_lock<std::recursive_mutex> held(order, std::defer_lock); if (races) held.lock();
            auto apply = [&](u64 old, u64 x, u64 y) -> u64 {
                old &= mk; x &= mk; y &= mk;
                switch (i.sub) { case A_ADD: return t == F32 ? of(f(old) + f(x)) : t == F64 ? of(g(old) + g(x)) : (old + x) & mk; case A_AND: return old & x; case A_OR: return old | x; case A_XOR: return old ^ x; case A_EXCH: return x; case A_CAS: return old == x ? y : old; case A_INC: return old >= x ? 0 : old + 1; case A_DEC: return old == 0 || old > x ? x : old - 1;
                    default: { bool less = t == F32 ? f(old) < f(x) : t == F64 ? g(old) < g(x) : sg ? sx(old, n) < sx(x, n) : old < x; return (i.sub == A_MIN) == less ? old : x; } } };
            LANES(u8* q = mem(i, b, w, l, i.sp, a[l] + u64(i.off), n, true); u64 old; if (n == 4) { u32* at = reinterpret_cast<u32*>(q); u32 o = __atomic_load_n(at, __ATOMIC_ACQUIRE); while (!__atomic_compare_exchange_n(at, &o, u32(apply(o, v[l], v2 ? v2[l] : 0)), false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {} old = o; }
                  else { u64* at = reinterpret_cast<u64*>(q); u64 o = __atomic_load_n(at, __ATOMIC_ACQUIRE); while (!__atomic_compare_exchange_n(at, &o, apply(o, v[l], v2 ? v2[l] : 0), false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {} old = o; } if (held) pass(i, b, w, l, i.sp, a[l] + u64(i.off), true, i.sub != A_CAS || (old & mk) == (v[l] & mk)); if (!i.d.empty()) D(0)[l] = old);
            return; }
        case O_ACTIVE: { u64* d = D(0); LANES(d[l] = m); return; }
        case O_SHFLSYNC: sync(b, w, i, m); return;
        case O_CPASYNC: { const u64 *a = &w.r[size_t(i.extra[0]) * 32], *c = &w.r[size_t(i.extra[1]) * 32], *z = &w.r[size_t(i.extra[2]) * 32], *e = i.extra.size() > 3 ? &w.r[size_t(i.extra[3]) * 32] : z;
            LANES(u64 k = u32(z[l]), have = u32(e[l]); if (have > k) bad(i, b, w, l, "copies more than there is room for"); fill(i, b, w, l, a[l] + i.targets[0], k); if (have) { asks(w, l, c[l] + i.targets[1]); if (races) mem(i, b, w, l, GLOBAL, c[l] + i.targets[1], have, false); } w.copies.push_back({u32(a[l] + i.targets[0]), c[l] + i.targets[1], u32(k), u32(have), -1, &i, l})); return; }
        // What a lane asked for is in shared memory only after it waits. Until then its bytes are spoiled.
        case O_CPCOMMIT: { LANES(++w.groups[l]); for (auto& c : w.copies) if (c.group < 0 && (m >> c.lane & 1)) c.group = w.groups[c.lane]; return; }
        case O_CPWAIT: { vector<Copy> left; for (auto& c : w.copies) if ((m >> c.lane & 1) && (i.off < 0 || (c.group >= 0 && c.group <= w.groups[c.lane] - i.off))) finish(i, b, w, c, true); else left.push_back(c); w.copies = left; return; }
        case O_CPBULK: { const u64 *a = &w.r[size_t(i.extra[0]) * 32], *c = &w.r[size_t(i.extra[1]) * 32], *z = &w.r[size_t(i.extra[2]) * 32], *e = &w.r[size_t(i.extra[3]) * 32];
            LANES(u64 k = u32(z[l]); if (k % 16) bad(i, b, w, l, "a bulk copy of " + std::to_string(k) + " bytes"); late(i, b, w, l, u32(e[l] + i.targets[2]), a[l] + i.targets[0], c[l] + i.targets[1], k)); return; }
        case O_CPTENSOR: { const u64 *a = &w.r[size_t(i.extra[0]) * 32], *c = &w.r[size_t(i.extra[1]) * 32], *e = &w.r[size_t(i.extra[2]) * 32];
            LANES(Tmap tm; for (u64 q = 0; q < sizeof tm; q += 8) memcpy(reinterpret_cast<u8*>(&tm) + q, mem(i, b, w, l, GENERIC, c[l] + q, 8, false), 8); if (tm.magic != 0x74656e736f72ull) bad(i, b, w, l, "not a tensor map");
                  if (tm.rank != 2) bad(i, b, w, l, "rank"); i64 x0 = i32(S(0)[l]), y0 = i32(S(1)[l]); u64 row = u64(tm.box[0]) * tm.elem; u64 to = a[l] + u64(i.off);
                  u64 turn = tm.swizzle > 16 ? tm.swizzle / 16 - 1 : 0; if (to % 128 || turn && (to % (8 * tm.swizzle) || row > tm.swizzle)) bad(i, b, w, l, "a tensor copy to an address or of a width that its map doesn't allow");
                  for (u32 y = 0; y < tm.box[1]; ++y) for (u64 x = 0, k; x < row; x += k) {
                      i64 gx = x0 + i64(x / tm.elem), gy = y0 + y; auto inside = [&](i64 at) { return at >= 0 && gy >= 0 && at < tm.dims[0] && gy < tm.dims[1]; };
                      k = x % 16 == 0 && x + 16 <= row && inside(gx) && inside(gx + 16 / tm.elem - 1) ? 16 : tm.elem; u64 q = y * row + x; q ^= (q >> 7 & turn) << 4;
                      late(i, b, w, l, u32(e[l] + u64(i.dw)), to + q, tm.base + u64(gy) * tm.stride[0] + u64(gx) * tm.elem, k, inside(gx)); }); return; }
        case O_MBAR: { const u64* a = &w.r[size_t(i.extra[0]) * 32]; const bool gives = (i.sub == 1 || i.sub == 2) && !i.bop;
            LANES(u64 at = a[l] + u64(i.off); if (i.sub == 0) { u64 k = S(0)[l] & 0x3FF; u64 v = k | k << 12 | 1ull << 53; memcpy(mem(i, b, w, l, SHARED, at, 8, true), &v, 8); b.ends.erase(u32(at)); } else if (gives) hand(b, w, l, at, false);
                  if (i.sub == 0) {} else if (i.sub == 1) arrive(i, b, w, l, at, 1, 0); else if (i.sub == 2) arrive(i, b, w, l, at, 1, i64(u32(S(0)[l]))); else if (i.sub == 3) arrive(i, b, w, l, at, 0, i64(u32(S(0)[l])));
                  else { land(i, b, w, u32(at)); u64 v; memcpy(&v, mem(i, b, w, l, SHARED, at, 8, false), 8); D(0)[l] = (v >> 63) != (S(0)[l] & 1); if ((D(0)[l] & 1) && !i.bop) hand(b, w, l, at, true); }); return; }
        // Prefetched lines of 128 bytes are counted in a buffer `prefetched NAME`, a byte for each, if the test has one.
        case O_DISCARD: { const u64 *a = &w.r[size_t(i.extra[0]) * 32], *c = S(0); LANES(u64 k = c[l]; for (u64 q = 0; q < k; q += 16) memset(mem(i, b, w, l, GLOBAL, a[l] + u64(i.off) + q, 16, true), 0xDB, 16)); return; }
        default: bad(i, b, w, __builtin_ctz(m), "not modelled");
    }
}
// What the warp did before it arrives at a barrier in shared memory is known to those who see the end of the phase.
void Run::hand(Block& b, Warp& w, int lane, u64 at, bool over) {
    if (races) { auto& it = b.ends[u32(at)]; auto& k = w.knows[lane]; if (over) learn(b, k, it[1]); else { ++k.step; it[0] = both(it[0], all(b, w.id * 32 + lane, k.near, k.far, k.step)); } }
}
// Arrivals and bytes at a barrier in shared memory. Copies end when they are issued, so their bytes only count down.
// Bits 0 to 11 have how many arrive in a phase, 12 to 23 how many are left, 24 to 62 the bytes, and 63 the phase.
void Run::arrive(Ins& i, Block& b, Warp& w, int lane, u64 at, int count, i64 bytes) {
    u8* q = mem(i, b, w, lane, SHARED, at, 8, true); u64 v; memcpy(&v, q, 8); u64 want = v & 0xFFF; i64 left = i64(v >> 12 & 0xFFF) - count, tx = i64(v >> 24 & 0x7FFFFFFFFFull) - (1ll << 29) + bytes; u64 phase = v >> 63;
    if (left < 0) bad(i, b, w, lane, "more arrivals than the barrier has");
    if (left == 0 && tx == 0) { phase ^= 1; left = i64(want); auto& ends = b.ends[u32(at)]; ends[1] = std::move(ends[0]); ends[0] = nullptr; }
    v = want | u64(left) << 12 | u64(tx + (1ll << 29)) << 24 | phase << 63; memcpy(q, &v, 8);
}

// A copy that a barrier in shared memory counts. Its bytes are there once somebody looks at the barrier, and spoiled before.
void Run::late(Ins& i, Block& b, Warp& w, int lane, u64 bar, u64 to, u64 from, u64 n, bool in) {
    to = u32(to); if (to + n > b.shared.size()) bad(i, b, w, lane, "copies past the end of shared memory"); memset(b.shared.data() + to, 0xA5, n);
    if (races) { std::fill_n(b.wrote.begin() + to, n, 0); std::fill_n(b.first.begin() + to, n, 0); for (u64 k = to / p.fine; k < (to + n + p.fine - 1) / p.fine; ++k) b.seen[k].by.clear(); if (in) for (u64 q = 0; q < n;) { u64 k = std::min<u64>(16, n - q); mem(i, b, w, lane, GLOBAL, from + q, k, false); q += k; } }
    if (in) mem(i, b, w, lane, GLOBAL, from, n > 16 ? 16 : n, false);
    b.bulk[bar].push_back({to, from, u32(n), u32(in ? n : 0), 0, &i, lane});
}
void Run::land(Ins& i, Block& b, Warp& w, u64 bar) {
    auto it = b.bulk.find(bar); if (it == b.bulk.end()) return; auto all = std::move(it->second); b.bulk.erase(it); i64 sum = 0; quiet = true;
    for (auto& c : all) { memset(b.shared.data() + c.to, 0, c.size); for (u64 q = 0; q < c.have;) { u64 k = std::min<u64>(16, c.have - q); memcpy(b.shared.data() + c.to + q, mem(i, b, w, c.lane, GLOBAL, c.from + q, k, false), k); q += k; } sum += c.size; }
    quiet = false; arrive(i, b, w, all[0].lane, bar, 0, -sum);
}

// Instructions that several lanes do together. `m` has the lanes that are here.
void Run::sync(Block& b, Warp& w, Ins& i, u32 m) {
    const T t = i.t; const int n = bytes_of(t); const u64 mk = mask_of(n);
    switch (i.op) {
        case O_WARPBAR: if (races && !weaker(i)) join({{&w, m}}); return;
        case O_SHFLSYNC: {
            const u64 *a = S(0), *c = S(1), *e = S(2); u64 o[32]; bool ok[32];
            LANES(int by = int(c[l]) & 31; u32 z = u32(e[l]); int seg = z >> 8 & 31; int top = (l & seg) | (int(z & 31) & ~seg); int low = l & seg; int j; bool v;
                  if (i.sub == 0) { j = l - by; v = j >= top; } else if (i.sub == 1) { j = l + by; v = j <= top; } else if (i.sub == 2) { j = l ^ by; v = j <= top; } else { j = low | (by & ~seg); v = j <= top; }
                  if (!v) j = l; if (!(m >> j & 1)) { note("a lane that isn't there gives the value of `" + i.text.substr(0, 90) + "`"); o[l] = 0xDEADBEEF; } else o[l] = a[j] & mk; ok[l] = v);
            u64* d = D(0); LANES(d[l] = o[l]); if (i.d.size() > 1) { u64* p1 = D(1); LANES(p1[l] = ok[l]); } return; }
        case O_VOTE: { const u64* a = S(0); u32 want = u32(S(1)[__builtin_ctz(m)]) & m, yes = 0; for (u32 x = want; x; x &= x - 1) { int l = __builtin_ctz(x); if (a[l] & 1) yes |= 1u << l; } u64* d = D(0); LANES(d[l] = i.sub == 0 ? yes == want : i.sub == 1 ? yes != 0 : i.sub == 2 ? yes == want || yes == 0 : yes); return; }
        case O_REDUX: {
            const u64* a = S(0); u32 want = u32(S(1)[__builtin_ctz(m)]) & m; u64 v = 0; bool first = true;
            for (u32 x = want; x; x &= x - 1) { int l = __builtin_ctz(x); u64 y = a[l] & mk; if (first) { v = y; first = false; continue; }
                if (t == F32) v = of(i.sub == 0 ? f(v) + f(y) : i.sub == 1 ? fmin_(f(v), f(y)) : fmax_(f(v), f(y)));
                else if (i.sub == 0) v = (v + y) & mk; else if (i.sub == 3) v &= y; else if (i.sub == 4) v |= y; else if (i.sub == 5) v ^= y;
                else { bool less = is_signed(t) ? sx(y, n) < sx(v, n) : y < v; if (less == (i.sub == 1)) v = y; } }
            u64* d = D(0); LANES(d[l] = v); return; }
        case O_MATCH: { const u64* a = S(0); u32 want = u32(S(1)[__builtin_ctz(m)]) & m; u64 o[32]; bool same = true; LANES(u32 z = 0; for (u32 y = want; y; y &= y - 1) { int j = __builtin_ctz(y); if ((a[j] & mk) == (a[l] & mk)) z |= 1u << j; } o[l] = z; same &= z == want); u64* d = D(0); LANES(d[l] = i.sub ? (same ? want : 0) : o[l]); if (i.d.size() > 1) { u64* p1 = D(1); LANES(p1[l] = same); } return; }
        case O_MMA: {
            if (m != ~0u) bad(i, b, w, __builtin_ctz(~m), "mma without all lanes");
            const int K = int(i.off), na = i.sub >> 4, nb = i.sub & 15; const T ta = i.t2, tb = T(i.bop); const bool sums = t == S32;
            int per = K / (na / 2 * 4), bits = 32 / per; static thread_local double A[16][64], B[8][64]; if (nb != na / 2) bad(i, b, w, 0, "mma operands");
            auto value = [&](T k, u32 x) -> double {  // one element
                switch (k) { case S8: return i8(x); case U8: return u8(x); case B16: return 0; case E2M1: return small(E2M1, bits == 8 ? x >> 2 & 15 : x & 15); case S32: return i32(x); case F32: return f(x); default: return small(k, x); } };
            for (int l = 0; l < 32; ++l) { int gr = l >> 2, th = l & 3;
                for (int r = 0; r < na; ++r) { u32 x = u32(S(r)[l]); for (int q = 0; q < per; ++q) A[gr + 8 * (r & 1)][per * th + (r >> 1) * 4 * per + q] = value(ta, bits == 32 ? x : x >> (bits * q) & ((1u << bits) - 1)); }
                for (int r = 0; r < nb; ++r) { u32 x = u32(S(na + r)[l]); for (int q = 0; q < per; ++q) B[gr][per * th + r * 4 * per + q] = value(tb, bits == 32 ? x : x >> (bits * q) & ((1u << bits) - 1)); } }
            double sa[16][2], sb[8][2]; bool scaled = !i.extra.empty(); int vec = i.sat ? 2 : 1;
            if (scaled) {
                // Lanes 4g and 4g + 1 have the scales of rows g and g + 8, and so have lanes 4g + 2 and 4g + 3. All four have those of column g.
                // Nobody says which of them a GPU reads if they disagree. `px_scales` chooses, and `px_differ` tells if it matters.
                const u64 *x = &w.r[size_t(i.extra[0]) * 32], *y = &w.r[size_t(i.extra[1]) * 32]; int ia = int(w.r[size_t(i.extra[2]) * 32]) & 3, ib = int(w.r[size_t(i.extra[4]) * 32]) & 3; if (vec == 2) { ia &= 1; ib &= 1; }
                const u32 used = vec == 2 ? 0xFFFF : 0xFF;
                for (int l = 0; l < 32; ++l) {
                    if (u32 other = u32(x[l]) ^ u32(x[l & ~2])) { bool matters = other >> (8 * vec * ia) & used; if (matters) differ |= 1; note(matters ? "lanes disagree on the scales of A" : "lanes disagree on bytes beside the scales of A"); }
                    if (u32 other = u32(y[l]) ^ u32(y[l & ~3])) { bool matters = other >> (8 * vec * ib) & used; if (matters) differ |= 2; note(matters ? "lanes disagree on the scales of B" : "lanes disagree on bytes beside the scales of B"); }
                }
                for (int gr = 0; gr < 8; ++gr) for (int q = 0; q < vec; ++q) {
                    int k = ia * vec + q, h = ib * vec + q; const u64 *xs = x + 4 * gr + scales[0], *ys = y + 4 * gr + scales[1];
                    sa[gr][q] = small(UE8M0, u32(xs[0]) >> (8 * k) & 255); sa[gr + 8][q] = small(UE8M0, u32(xs[1]) >> (8 * k) & 255); sb[gr][q] = small(UE8M0, u32(ys[0]) >> (8 * h) & 255);
                }
            }
            // The operands are read before any result is written: a result's register may be one of the sums that go in.
            u64 olds[4][32]; for (int r = 0; r < 4; ++r) memcpy(olds[r], S(na + nb + r), sizeof olds[r]);
            for (int l = 0; l < 32; ++l) for (int r = 0; r < 4; ++r) {
                int row = (l >> 2) + 8 * (r >> 1), col = 2 * (l & 3) + (r & 1); u64 old = olds[r][l]; double v = 0;
                if (scaled) { for (int q = 0; q < vec; ++q) { double z = 0; for (int k = q * K / vec; k < (q + 1) * K / vec; ++k) z += A[row][k] * B[col][k]; v += z * sa[row][q] * sb[col][q]; } } else for (int k = 0; k < K; ++k) v += A[row][k] * B[col][k];
                D(r)[l] = sums ? u32(i64(i32(old)) + i64(v)) : of(float(double(f(old)) + v));
            }
            return; }
        case O_WMMALD: { if (m != ~0u) bad(i, b, w, __builtin_ctz(~m), "wmma without all lanes"); int R = int(i.d.size()); u64 at = w.r[size_t(i.extra[0]) * 32] + u64(i.off); u64 stride = u32(w.r[size_t(i.extra[1]) * 32]);
            for (int l = 0; l < 32; ++l) for (int r = 0; r < R; ++r) { u32 v = 0; if (t == F16) for (int h = 0; h < 2; ++h) { int k = (l * 2 * R + 2 * r + h) % 256; int row = k / 16, col = k % 16; u16 x; memcpy(&x, mem(i, b, w, l, SHARED, at + 2 * (i.bop ? col * stride + row : row * stride + col), 2, false), 2); v |= u32(x) << (16 * h); } else { int k = (l * R + r) % 256; int row = k / 16, col = k % 16; memcpy(&v, mem(i, b, w, l, SHARED, at + 4 * (i.bop ? col * stride + row : row * stride + col), 4, false), 4); } D(r)[l] = v; } return; }
        case O_WMMAST: { int R = int(i.s.size()); u64 at = w.r[size_t(i.extra[0]) * 32] + u64(i.off); u64 stride = u32(w.r[size_t(i.extra[1]) * 32]); for (int l = 0; l < 32; ++l) for (int r = 0; r < R; ++r) { int k = (l * R + r) % 256; int row = k / 16, col = k % 16; u32 v = u32(S(r)[l]); memcpy(mem(i, b, w, l, SHARED, at + 4 * (i.bop ? col * stride + row : row * stride + col), 4, true), &v, 4); } return; }
        case O_WMMA: { if (m != ~0u) bad(i, b, w, __builtin_ctz(~m), "wmma without all lanes"); int R = int(i.d.size()); int ha = int(i.s.size() - R) / 2; double A[256], B[256]; for (int l = 0; l < 32; ++l) for (int r = 0; r < ha; ++r) for (int h = 0; h < 2; ++h) { int k = (l * 2 * ha + 2 * r + h) % 256; A[k] = small(F16, u32(S(r)[l]) >> (16 * h) & 0xFFFF); B[k] = small(F16, u32(S(ha + r)[l]) >> (16 * h) & 0xFFFF); }
            vector<u64> olds(size_t(R) * 32); for (int r = 0; r < R; ++r) memcpy(&olds[size_t(r) * 32], S(2 * ha + r), 32 * sizeof(u64));
            for (int l = 0; l < 32; ++l) for (int r = 0; r < R; ++r) { int k = (l * R + r) % 256; double v = f(olds[size_t(r) * 32 + l]); for (int q = 0; q < 16; ++q) v += A[k / 16 * 16 + q] * B[q * 16 + k % 16]; D(r)[l] = of(float(v)); } return; }
        case O_LDMATRIX: { if (m != ~0u) bad(i, b, w, __builtin_ctz(~m), "ldmatrix without all lanes"); int R = int(i.d.size()); const u64* a = &w.r[size_t(i.extra[0]) * 32]; u16 M[4][8][8]; for (int k = 0; k < R; ++k) for (int row = 0; row < 8; ++row) memcpy(M[k][row], mem(i, b, w, 8 * k + row, SHARED, a[8 * k + row] + u64(i.off), 16, false), 16);
            for (int l = 0; l < 32; ++l) for (int k = 0; k < R; ++k) { int y = l >> 2, x = 2 * (l & 3); D(k)[l] = i.sub ? u32(M[k][x][y]) | u32(M[k][x + 1][y]) << 16 : u32(M[k][y][x]) | u32(M[k][y][x + 1]) << 16; } return; }
        case O_STMATRIX: { int R = int(i.s.size()); const u64* a = &w.r[size_t(i.extra[0]) * 32]; u16 M[4][8][8]; for (int l = 0; l < 32; ++l) for (int k = 0; k < R; ++k) { int y = l >> 2, x = 2 * (l & 3); u32 v = u32(S(k)[l]); (i.sub ? M[k][x][y] : M[k][y][x]) = u16(v); (i.sub ? M[k][x + 1][y] : M[k][y][x + 1]) = u16(v >> 16); } for (int k = 0; k < R; ++k) for (int row = 0; row < 8; ++row) memcpy(mem(i, b, w, 8 * k + row, SHARED, a[8 * k + row] + u64(i.off), 16, true), M[k][row], 16); return; }
        default: bad(i, b, w, 0, "not modelled");
    }
}

// ---------------------------------------------------------------- for Python
static thread_local string g_error, g_text;
static thread_local u64 g_hinted = 0;
static thread_local string g_early;
extern "C" {
const char* px_error() { return g_error.c_str(); }
void* px_open(const char* path) { try { return new Module(path); } catch (std::exception& e) { g_error = e.what(); return nullptr; } }
const char* px_find(void* m, const char* name) { try { g_text = static_cast<Module*>(m)->find(name); return g_text.c_str(); } catch (std::exception& e) { g_error = e.what(); return nullptr; } }
const char* px_names(void* m) { g_text.clear(); for (auto& s : static_cast<Module*>(m)->pretty) g_text += s + "\n"; return g_text.c_str(); }
// One line: name, place, size, whether it is a pointer, and the pointer's alignment.
const char* px_params(void* m, const char* kernel) {
    try { auto& p = static_cast<Module*>(m)->program(kernel); std::ostringstream o; o << p.shared_bytes << " " << p.reqntid[0] << " " << p.reqntid[1] << " " << p.reqntid[2] << " " << p.code.size() << "\n"; for (auto& q : p.params) o << q.name << " " << q.at << " " << q.size << " " << q.ptr << " " << q.ptr_align << "\n"; g_text = o.str(); return g_text.c_str(); }
    catch (std::exception& e) { g_error = e.what(); return nullptr; }
}
int px_set(void* m, const char* var, const void* data, u64 n) { auto& v = static_cast<Module*>(m)->vars; int hit = 0; for (auto& [k, x] : v) if (k.find(var) != string::npos && x.sp != SHARED) { if (n > x.init.size()) { g_error = "too long"; return -1; } memcpy(x.init.data(), data, n); ++hit; } return hit; }
// Places a kernel's own variable in shared memory whose name ends in `var` at a multiple of `n`, whatever it is declared for.
int px_align(void* m, const char* kernel, const char* var, u64 n) {
    auto& M = *static_cast<Module*>(m); M.better[{kernel, var}] = n; M.programs.erase(kernel);
    try { for (auto& [name, at] : M.program(kernel).shared_at) if (name.ends_with(var)) return at % n == 0 && (!M.unlucky || at / n % 2); }
    catch (std::exception& e) { g_error = e.what(); }
    return 0;
}
// From now on each array in shared or local memory gets the least lucky place that its declaration allows. The driver may give it any.
void px_unlucky(void* m) { static_cast<Module*>(m)->unlucky = true; }
// From now on time passes in this kernel, see `ticks`.
void px_ticks(void* m, const char* kernel) { auto& M = *static_cast<Module*>(m); if (M.ticks.insert(kernel).second) M.programs.erase(kernel); }
// The next launch runs only these blocks of its grid. A kernel whose size is fixed takes too long otherwise.
static vector<int> g_only;
void px_only(const int* blocks, int n) { g_only.assign(blocks, blocks + n); }
// Where the next launch notes what it does with each byte of the buffers, one array for each of them: 1 if it writes, 2 if it's an atomic operation, 4 if
// it writes with an order or volatile, 8 if it reads so, and 16 for any other read.
static vector<u8*> g_watch;
void px_watch(const u64* ways, int n) { g_watch.clear(); for (int q = 0; q < n; ++q) g_watch.push_back(reinterpret_cast<u8*>(ways[q])); }
// In the next launch a sum of two products, or of one and something else, is fused with its first (1) or its second (2) if ptxas may do so.
// With 3, `px_ways` says which.
static int g_fuse = 0;
void px_fuse(int which) { g_fuse = which; }
// Which lane of each four a matrix product takes its scales from in the next launch: 0 to 3 for B. For A it's 0 or 2, and the lane after it has
// those of the other rows.
static int g_scales[2] = {0, 0}, g_differ = 0;
void px_scales(int a, int b) { g_scales[0] = a & 2; g_scales[1] = b & 3; }
// Whether the lanes disagreed on scales in the last launch, in the bytes that a product uses: 1 for A, 2 for B, 3 for both.
int px_differ() { return g_differ; }
// The next launch with clocks takes these instructions for ones that order nothing. What they do stays the same.
static std::set<int> g_weak;
void px_weak(const int* at, int n) { g_weak = {at, at + n}; }
// Whether an instruction orders memory: `a`, `r` or `b` for an acquire, a release or both, `f` for a fence, `w` for a barrier of a warp, `s` for one of a block, `m` for one in shared memory, or `-`.
const char* px_ordering(void* m, const char* kernel) {
    g_text.clear(); for (auto& i : static_cast<Module*>(m)->program(kernel).code) g_text += i.op == O_FENCE ? 'f' : i.op == O_WARPBAR ? 'w' : i.op == O_BAR || i.op == O_BARRED ? 's' : i.op == O_MBAR ? 'm' : i.sem && (i.op == O_LD || i.op == O_ST || i.op == O_ATOM) ? "-arb"[i.sem] : '-';
    return g_text.c_str();
}
// What the CPU and the card did before the next launch. `flags` are an address and whether the flag is up, `spans` an address, a size, 1 if the card read the bytes
// or 0 if it wrote them, a number of flags, and for each its number and whether a launch must look at it first.
static Outside g_outside;
void px_outside(const u64* flags, int nflags, const u64* spans, int nspans) {
    g_outside = {}; for (int k = 0; k < nflags; ++k) { g_outside.flags.push_back(flags[2 * k]); g_outside.up.push_back(flags[2 * k + 1] != 0); }
    for (int k = 0; k < nspans; ++k) { Span it{spans[0], spans[1], spans[2] != 0, {}}; const u64 n = spans[3]; spans += 4; for (u64 q = 0; q < n; ++q, spans += 2) it.by.push_back({int(spans[0]), spans[1] != 0}); g_outside.spans.push_back(it); }
}
// Returns 0, or 1 with px_error. `out` gets the count of instructions.
int px_run(void* m, const char* kernel, const int* grid, const int* block, const void* params, u64 nparams, u64 dyn, const u64* bufs, int nbufs, const char* names, int jobs, u64 limit, int flip, int reverse, int races, u64 seed, u64* out) {
    try {
        Module& M = *static_cast<Module*>(m); Program& p = M.program(kernel); Run r(p); memcpy(r.grid, grid, 12); memcpy(r.block, block, 12);
        for (int c = 0; c < 3; ++c) if (p.reqntid[0] && p.reqntid[c] != block[c]) fail("this kernel wants blocks of " + std::to_string(p.reqntid[0]) + " x " + std::to_string(p.reqntid[1]) + " x " + std::to_string(p.reqntid[2]));
        r.params.assign(static_cast<const u8*>(params), static_cast<const u8*>(params) + nparams); r.dyn = dyn; r.jobs = jobs; r.only = std::exchange(g_only, {}); for (int n : r.only) if (n < 0 || n >= grid[0] * grid[1] * grid[2]) fail("no such block"); r.limit = limit; r.flip = flip; r.reverse = reverse; r.races = r.brief = races; r.weak = std::exchange(g_weak, {}); r.fuse = std::exchange(g_fuse, 0); for (int q = 0; q < 2; ++q) r.scales[q] = std::exchange(g_scales[q], 0); r.module = &M; r.trace = g_trace.mode && r.fuse == 3 ? &g_trace : nullptr; r.seed = seed; r.threads_in_block = block[0] * block[1] * block[2];
        auto ns = split(names, '\n'); for (int q = 0; q < nbufs; ++q) r.bufs.push_back({bufs[3 * q], bufs[3 * q + 1], bufs[3 * q + 2] != 0, string(ns[q])});
        auto watched = std::exchange(g_watch, {}); for (size_t q = 0; q < watched.size() && q < r.bufs.size(); ++q) r.bufs[q].ways = watched[q];
        for (auto& [k, v] : M.vars) if (v.sp != SHARED && !v.init.empty()) r.bufs.push_back({u64(reinterpret_cast<uintptr_t>(v.init.data())), v.init.size(), v.sp == GLOBAL, k});
        struct Shadow { vector<void*> all; ~Shadow() { for (auto* q : all) free(q); } } shadow;
        if (races) for (auto& q : r.bufs) if (q.writable) { q.wrote = static_cast<u64*>(calloc(q.size, 8)); q.both = static_cast<u8*>(calloc(q.size, 1)); q.still = static_cast<u32*>(calloc(q.size, 4)); q.changed = static_cast<u32*>(calloc(q.size, 4)); for (void* it : {(void*)q.wrote, (void*)q.both, (void*)q.still, (void*)q.changed}) shadow.all.push_back(it); }
        if (races) {
            // A first run says which bytes the launch writes. Only for these does it matter who read them.
            vector<std::pair<Buffer*, vector<u8>>> was; for (auto& q : r.bufs) if (q.writable) was.push_back({&q, vector<u8>(reinterpret_cast<u8*>(q.at), reinterpret_cast<u8*>(q.at) + q.size)});
            Run first(p); first.bufs = r.bufs; for (auto& q : first.bufs) { q.wrote = nullptr; q.both = nullptr; q.ways = nullptr; } first.params = r.params; memcpy(first.grid, grid, 12); memcpy(first.block, block, 12); first.dyn = dyn; first.jobs = jobs; first.only = r.only; first.limit = limit; first.reverse = reverse; first.brief = true; for (int q = 0; q < 2; ++q) first.scales[q] = r.scales[q]; first.module = &M; first.seed = seed; first.threads_in_block = r.threads_in_block;
            first.go(); if (!first.error.empty()) { g_error = first.error; return 1; }
            for (auto& [q, bytes] : was) { memcpy(reinterpret_cast<void*>(q->at), bytes.data(), bytes.size()); for (u64 k = 0; k < q->size; ++k) { q->both[k] = q->changed[k] != 0; q->changed[k] = q->still[k] = 0; } }
        }
        if (auto it = std::exchange(g_outside, {}); races && !it.flags.empty()) r.outside(std::move(it));
        r.go(); r.changed(); if (races) { r.unsent(); r.strangers(); } *out = r.done_ins; g_hinted = r.hinted; g_differ = r.differ; g_early = string(r.waits ? "w" : "-") + (r.goes ? "g" : "-"); for (int q = 0; q < nbufs; ++q) g_early += char('0' + r.bufs[q].early); g_text.clear(); for (auto& s : r.notes) g_text += s + "\n";
        if (!r.error.empty()) { g_error = r.error; return 1; } return 0;
    } catch (std::exception& e) { g_error = e.what(); return 1; }
}
unsigned long long px_hinted() { return g_hinted; }
// `w` if the kernel waited for the one before it, and `g` if it let the next one start early. Then for each buffer, 1 if a lane read it before it waited for the kernel before, 2 if one wrote to it, 3 if both.
const char* px_early() { return g_early.c_str(); }
const char* px_notes() { return g_text.c_str(); }
// Which instructions ran: a character for each, and with `reset` a new count.
const char* px_cover(void* m, const char* kernel, int reset) { auto& p = static_cast<Module*>(m)->program(kernel); g_text.clear(); for (auto& i : p.code) { g_text += i.hits.load() ? '1' : '0'; if (reset) i.hits = 0; } return g_text.c_str(); }
const char* px_line(void* m, const char* kernel, int at) { auto& p = static_cast<Module*>(m)->program(kernel); g_text = p.code[at].text; return g_text.c_str(); }
// How many of the sums that ran ptxas may fuse with a product.
int px_fusable(void* m, const char* kernel) { int n = 0; for (auto& i : static_cast<Module*>(m)->program(kernel).code) n += i.hits.load() && (i.ways[0].open || i.ways[1].open); return n; }
// A file with this kernel alone and what it needs. `px_sums` gives lines of it.
const char* px_alone(void* m, const char* kernel) {
    auto& M = *static_cast<Module*>(m); g_text.clear(); for (auto w : split(string_view(M.text).substr(0, M.head), '\n')) if (w.starts_with(".version") || w.starts_with(".target") || w.starts_with(".address_size")) g_text += string(w) + "\n";
    for (auto [a, z] : M.parts(kernel)) g_text += M.spread(a, z) + "\n"; return g_text.c_str();
}
// The sums that name no rounding mode and may use a product that names none: the instruction, its line, and for both operands what
// it is: `-` no such product, `?` one of several values, of which one is such a product, `=` an exact one, `*` another one. Then the product's
// instruction and line.
const char* px_sums(void* m, const char* kernel) {
    try {
        auto& M = *static_cast<Module*>(m); auto& p = M.program(kernel); std::map<size_t, std::pair<size_t, int>> starts; int line = 3; std::ostringstream o;
        auto lines = [&](size_t a, size_t z) { string part = M.spread(a, z); return int(std::count(part.begin(), part.end(), '\n')); };
        for (auto [a, z] : M.parts(kernel)) { starts[a] = {z, line}; line += lines(a, z) + 1; }
        auto line_of = [&](const Ins& i) { auto it = std::prev(starts.upper_bound(i.at)); return it->second.second + lines(it->first, i.at) + 1; };
        std::set<int> loose; for (int turn = 0; turn < 4; ++turn) for (auto& i : p.code) if ((i.op == O_MUL && i.open) || (((i.op == O_MOV && !i.sub) || i.op == O_NEG) && i.s.size() == 1 && loose.count(i.s[0]))) loose.insert(i.d[0]);
        for (auto& i : p.code) if (i.open && (i.op == O_ADD || i.op == O_SUB)) {
            string out; bool any = false;
            for (int k = 0; k < 2; ++k) { auto& y = i.ways[k]; bool q = y.keep < 0 && loose.count(i.s[k]); any |= y.open || q; out += y.open ? y.exact ? " =" : " *" : q ? " ?" : " -"; out += " " + std::to_string(y.from) + " " + std::to_string(y.open ? line_of(p.code[y.from]) : 0); }
            if (any) o << &i - p.code.data() << " " << line_of(i) << out << "\n";
        }
        g_text = o.str(); return g_text.c_str();
    } catch (std::exception& e) { g_error = e.what(); return nullptr; }
}
// For runs with `px_fuse(3)`: a character for each instruction, `1` or `2` for a sum that is fused with its first or its second product.
void px_ways(void* m, const char* kernel, const char* how) { auto& c = static_cast<Module*>(m)->program(kernel).code; for (size_t k = 0; k < c.size() && how[k]; ++k) { c[k].way = u8(how[k] - '0'); c[k].rounded = 0; } }
int px_rounded(void* m, const char* kernel, int at) { return int(std::min<u32>(static_cast<Module*>(m)->program(kernel).code[at].rounded, INT32_MAX)); }
// See `Trace`. 0 forgets all, and 3 is 1 with `named`, which lasts until then.
void px_trace(int mode) { g_trace.named = mode == 3 || (mode && g_trace.named); g_trace.mode = mode == 3 ? 1 : mode; if (!mode) g_trace.sums.clear(); }
// For each sum of either kernel: how many times the other kernel had the same result, another one, and never this sum at all. Then a sum of the other's that differs.
const char* px_traced(void* mine) {
    std::map<std::pair<const Program*, int>, std::array<u64, 5>> all; std::map<std::pair<const Program*, int>, std::pair<const Program*, int>> other;
    for (auto& [key, seen] : g_trace.sums) for (auto& x : seen) {
        bool met = false, same = false; const Trace::Seen* at = nullptr; for (auto& y : seen) if (y.module != x.module) { met = true; same |= y.result == x.result; at = &y; }
        auto who = std::pair(x.program, x.ins); ++all[who][same ? 0 : met ? 1 : 2]; all[who][3] = x.module == mine; if (met && !same) other.emplace(who, std::pair(at->program, at->ins));
    }
    std::ostringstream o; for (auto& [who, n] : all) { auto it = other.find(who); o << (n[3] ? 0 : 1) << " " << who.first->name << " " << who.second << " " << n[0] << " " << n[1] << " " << n[2] << " " << (it == other.end() ? "-" : it->second.first->name) << " " << (it == other.end() ? -1 : it->second.second) << "\n"; }
    g_text = o.str(); return g_text.c_str();
}
int px_dest(void* m, const char* kernel, int at) { auto& i = static_cast<Module*>(m)->program(kernel).code[at]; return i.d.empty() ? 0 : i.op == O_CVTA_TO || i.op == O_CVTA_FROM ? 0 : 1; }
}
