// Compares `kinds` with the C++ that it replaces, by way of the program `kinds_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   sh tests/kinds_parts.sh $DS41 parts
//   g++ -std=c++20 -O2 -I$DS41/include -Iparts tests/kinds_diff.cpp -o kinds_diff && ./kinds_diff COUNT SEED ./kinds_run
//
// `read_in_layer`, `layers_of`, `border_of` and `Piles` are the C++ itself. So is `build`, which takes, gives back and
// maps the memory. Its `Pages` has a stand-in here that writes down what is asked of it, and the kinds are made up.
#include "ds41_pack.h"
#include "ds41_page_kinds.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>

using Words = std::vector<uint32_t>;
namespace {
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
uint64_t free_mib = 0;
// What `build` did, in its order.
struct Did { char what; size_t number; };
std::vector<Did> did;
std::vector<size_t> mapped;
std::vector<uint8_t> kinds;
int kinds_choice = 0;
} // namespace

namespace ds41::kv_vmm {
bool read_proc_memavailable_mib_noalloc(uint64_t& mib) { mib = free_mib; return true; }
}
namespace ds41::page_sort {
struct Report { int pages[3] = {0, 0, 0}; const char* why = ""; bool call_failed = false; };
}

namespace ds41::page_kinds {
namespace {
struct CUmemAllocationProp {};
CUmemAllocationProp on_this_gpu() { return {}; }
class Pages {
public:
    explicit Pages(const CUmemAllocationProp&) {}
    bool take(size_t bytes) { did.push_back({'t', bytes / kPageBytes}); return true; }
    bool map(const std::vector<size_t>& at) { mapped = at; return true; }
    bool give_back(size_t i) { did.push_back({'g', i}); return true; }
    void adopt(Pages&, size_t i) { did.push_back({'a', i}); }
};
struct Store { std::unique_ptr<Pages> stock; Piles piles; };
std::vector<uint8_t> sorted_pages(Pages&, size_t n, size_t, uint64_t, page_sort::Report&) {
    free_mib = ~uint32_t(0); // enough for all looks after this. `enough` below asks for those
    kinds.resize(n);
    const uint64_t share = below(11);
    size_t run = 0;
    uint8_t now = 0;
    for (uint8_t& kind : kinds) {
        const uint8_t any = below(40) == 0 ? 0 : below(10) < share ? 1 : 2;
        if (kinds_choice == 0) kind = any;                             // as they come
        else if (kinds_choice == 1) kind = below(3);                   // many unclear ones
        else if (kinds_choice == 2) kind = share < 5 ? 1 : 2;          // one kind only
        else { if (run-- == 0) { run = below(60); now = any; } kind = now; } // long stretches
    }
    return kinds;
}
#include "kinds_build.inc"
} // namespace
} // namespace ds41::page_kinds

namespace ds41::pack {
namespace {
#include "kinds_layer.inc"
} // namespace
} // namespace ds41::pack

using namespace ds41::page_kinds;
namespace {
void put(Words& out, uint64_t value) { out.push_back(uint32_t(value)); out.push_back(uint32_t(value >> 32)); }
void put(Words& out, const std::vector<int>& layers) {
    out.push_back(layers.size());
    for (const int layer : layers) out.push_back(layer == kCold ? 128 : layer);
}

int some_layer() {
    switch (below(6)) {
        case 0: return kCold;
        case 1: return below(2) ? kDraft : kBlock + kDraft;
        case 2: return below(200); // most of these aren't layers
        default: return below(kLayers) + (below(2) ? kBlock : 0);
    }
}

// Spans that don't overlap, as in a pack: some small, some of many pages, with gaps, and maybe past the end. Often all are
// quarters of pages, so that two layers have equally much of one.
std::vector<Span> spans(size_t& bytes) {
    std::vector<Span> all;
    const size_t quarter = below(3) ? 1 : kPageBytes / 4;
    size_t at = below(3) ? 0 : below(3 * kPageBytes);
    for (size_t left = below(60); left; --left) {
        const uint64_t limit = below(3) ? 4 * kPageBytes : below(4) ? 65536 : 20 * kPageBytes;
        const size_t len = (below(10) == 0 ? kPageBytes * below(4) : below(limit)) / quarter * quarter;
        all.push_back({at, len, some_layer()});
        at += len + (below(3) ? 0 : below(kPageBytes) / quarter * quarter);
        if (below(5) == 0) at = (at + kPageBytes - 1) / kPageBytes * kPageBytes;
    }
    bytes = below(4) ? at : below(at + 1);
    return all;
}

void layers(Words& in, Words& out, size_t bytes, const std::vector<Span>& all) {
    in.push_back(0); put(in, bytes); in.push_back(all.size());
    for (const Span& span : all) {
        put(in, span.at); put(in, span.bytes); in.push_back(span.layer == kCold ? 128 : span.layer);
    }
    put(out, layers_of(bytes, all));
}

size_t shares = 0, pages_seen = 0, no_page = 0, stretches = 0;

void share(Words& in, Words& out, std::vector<int> layer) {
    // A pack always has experts. Without any, `build` would take the pages of one or two Sparks, of which there are
    // fewer.
    if (std::none_of(layer.begin(), layer.end(), [](int l) { return l >= kBlock; })) layer.push_back(kBlock);
    const size_t cold = std::count(layer.begin(), layer.end(), int(kCold));
    const uint64_t keep = below(3) ? 3072 : below(9000);
    // From far too little to twice as much as is needed.
    free_mib = below(3) ? keep + 2 * (cold + kSparePages) + below(5 * layer.size() + 100) : below(20000);
    kinds_choice = below(4);
    did.clear(); mapped.clear();
    in.push_back(2); put(in, layer); in.insert(in.end(), {uint32_t(free_mib), uint32_t(keep)});
    Store store;
    Pages slab{CUmemAllocationProp{}};
    build(slab, layer, LayerBytes{}, keep, 0, store);
    out.push_back(kinds.size());
    ++shares; pages_seen += kinds.size();
    LayerBytes wanted{};
    for (const int l : layer) if (l != kCold) wanted[size_t(l % kBlock)] += kPageBytes;
    const Piles piles(kinds, wanted);
    in.push_back(1); in.push_back(kinds.size()); in.insert(in.end(), kinds.begin(), kinds.end()); put(in, layer);
    out.push_back(piles.border); out.push_back(piles.draft == 1);
    // Who got what, from what `build` did: `mapped` has the place of each handle that the slab took.
    std::vector<uint32_t> own(layer.size()), back(layer.size()), left;
    std::vector<std::array<uint32_t, 3>> pieces;
    std::vector<size_t> given;
    size_t handle = 0;
    for (const Did& one : did) {
        if (one.what == 'g') { given.push_back(one.number); continue; }
        const size_t at = mapped.at(handle++), len = one.what == 'a' ? 1 : one.number;
        if (one.what == 'a') own.at(at) = one.number + 1;
        if (one.what == 't' && layer[at] >= kBlock) {
            for (size_t i = 0; i < given.size(); ++i) back.at(at + i) = given[i] + 1;
            no_page += len - given.size();
            given.clear(); ++stretches;
        }
        pieces.push_back({uint32_t(at), uint32_t(len), uint32_t(layer[at] == kCold ? 128 : layer[at])});
    }
    std::sort(pieces.begin(), pieces.end());
    out.insert(out.end(), own.begin(), own.end()); out.insert(out.end(), back.begin(), back.end());
    out.push_back(given.size()); out.insert(out.end(), given.begin(), given.end());
    out.push_back(pieces.size());
    for (const auto& piece : pieces) out.insert(out.end(), piece.begin(), piece.end());
}

void enough(Words& in, Words& out) {
    const uint32_t pages = below(4) ? below(60000) : uint32_t(rng());
    const uint32_t handles = below(2) ? 0 : below(3) ? pages : uint32_t(rng());
    const uint64_t keep = below(8) ? below(9000) : uint32_t(rng());
    const uint64_t need = keep + ((pages * kPageBytes + handles * kHandleBytes) >> 20);
    free_mib = below(4) ? need + below(5) - std::min<uint64_t>(need, below(5)) : uint32_t(rng());
    free_mib = std::min<uint64_t>(free_mib, ~uint32_t(0));
    in.insert(in.end(), {3, uint32_t(free_mib), uint32_t(keep), pages, handles});
    bool is = true;
    try { room_for(pages, handles, keep); } catch (const Failed&) { is = false; }
    out.push_back(is);
}

void border(Words& in, Words& out) {
    std::vector<int> layer(below(300));
    for (int& l : layer) do l = some_layer(); while (l != kCold && (l % kBlock > kDraft || l > kBlock + kDraft));
    LayerBytes wanted{};
    for (const int l : layer) if (l != kCold) wanted[size_t(l % kBlock)] += kPageBytes;
    const uint32_t one = below(300), two = below(300);
    in.push_back(4); put(in, layer); in.insert(in.end(), {one, two});
    out.push_back(border_of(wanted, one * kPageBytes, two * kPageBytes));
}

// Names as in a pack, and some that are nearly so.
void reader(Words& in, Words& out) {
    static const char* const kNames[] = {
        "embed.weight", "head.weight", "norm.weight", "vision.norm.weight", "mtp.0.ffn.experts.3.w1.weight", "", "layers.",
        "layers..", "layers", "Layers.3.x", "embed.weigh", "embed.weights"};
    std::string name = kNames[below(std::size(kNames))];
    if (below(4)) {
        name = "layers.";
        if (below(10) == 0) name += "0";
        if (below(20) == 0) name += std::to_string(rng());
        else if (below(20)) name += std::to_string(below(3) ? below(42) : below(1000));
        if (below(20)) name += below(20) ? ".attn.wq_a.weight" : below(2) ? "." : "x.weight";
    }
    if (below(8) == 0 && !name.empty()) name[below(name.size())] = char(1 + below(255));
    if (below(50) == 0) name.resize(127, 'x');
    ds41::pack::TensorEntry entry{};
    std::memcpy(entry.name, name.data(), name.size());
    entry.section = below(3) ? below(9) : below(2) ? 3 : uint32_t(rng());
    in.insert(in.end(), {5, entry.section, uint32_t(name.size())});
    for (const char byte : name) in.push_back(uint8_t(byte));
    const int layer = ds41::pack::read_in_layer(entry, true);
    out.push_back(layer == kCold ? 128 : layer);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    if (!std::freopen("/dev/null", "w", stderr)) return 2; // `build` writes a line for each
    Words in, wanted;
    std::vector<size_t> ends;
    for (size_t i = 0; i < count; ++i) {
        size_t bytes = 0;
        const std::vector<Span> all = spans(bytes);
        layers(in, wanted, bytes, all);
        ends.push_back(wanted.size());
        share(in, wanted, layers_of(bytes, all));
        ends.push_back(wanted.size());
        enough(in, wanted);
        ends.push_back(wanted.size());
        border(in, wanted);
        ends.push_back(wanted.size());
        for (int k = 0; k < 4; ++k) { reader(in, wanted); ends.push_back(wanted.size()); }
    }
    const std::string name = "/tmp/kinds_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(wanted.size() + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = 0, start = 0;
    for (size_t i = 0; i < ends.size(); start = ends[i++])
        for (size_t at = start; at < ends[i]; ++at)
            if (at >= got.size() || got[at] != wanted[at]) {
                if (wrong++ < 5) std::printf("question %zu: word %zu is %u, and not %u\n", i, at - start,
                                             at < got.size() ? got[at] : 0, wanted[at]);
                break;
            }
    if (got.size() != wanted.size() || status) ++wrong;
    std::printf("%zu questions: %zu slabs with %zu sorted pages, %zu stretches of experts, %zu places without a page; "
                "exit %d: %zu wrong\n",
                ends.size(), shares, pages_seen, stretches, no_page, status, wrong);
    return wrong != 0;
}
