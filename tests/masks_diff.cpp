// Compares the messages of `masks::staged` with `StagedGrammarMasks` of the C++, by way of the program `masks_run`. DS41 is
// a checkout of ds41-fast at the commit in upstreams.json.
//   c++ -std=c++20 -O2 -I$DS41/include tests/masks_diff.cpp -o masks_diff && ./masks_diff COUNT SEED PROGRAM
//
// The struct is the C++ itself. The checks of a header repeat lines 3851 to 3857 of src/engine/06_cluster_mesh.cuh, which
// are in the cluster's class. The program differs on purpose: it takes only 0 and 1 for a flag, and it makes no message
// that the other ranks would refuse.
#include "ds41_grammar_mask.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
using ds41::grammar::StagedGrammarMasks;

std::mt19937_64 rng;
uint32_t any(uint32_t low, uint32_t high) { return std::uniform_int_distribution<uint32_t>(low, high)(rng); }
bool chance(int of) { return any(1, of) == 1; }

const uint32_t kMostRows = ds41::kMaxDecodeRows, kMostWords = ds41::grammar::vocab_words(ds41::kVocabSize) + 64u;

template <class T> void put_all(Words& out, const T* values, size_t count) {
    out.push_back(uint32_t(count));
    for (size_t i = 0; i < count; ++i) out.push_back(uint32_t(values[i]));
}
void say(Words& out, const StagedGrammarMasks& it) {
    put_all(out, it.row_active.data(), it.row_active.size());
    put_all(out, it.masks.data(), it.masks.size());
}

struct Sent { uint32_t rows, width, known; std::vector<uint8_t> payload; };
struct Counts { long made = 0, unmade = 0, read = 0, refused = 0, flags = 0; };

Sent make(Words& in, Words& out, Counts& counts) {
    // Mostly small ones, and sometimes one at a limit or just over it.
    uint32_t rows = chance(60) ? any(kMostRows - 1, kMostRows + 2) : any(0, 9);
    uint32_t width = chance(60) ? any(kMostWords - 1, kMostWords + 2) : any(0, 6);
    if (rows > 100 && width > 100) rows = any(1, 3);
    StagedGrammarMasks it;
    it.reset(int32_t(rows), width);
    in.insert(in.end(), {0u, width, rows});
    const int known = any(1, 3);
    for (uint32_t r = 0; r < rows; ++r) {
        it.row_active[r] = chance(known);
        in.push_back(it.row_active[r]);
        if (!it.row_active[r]) continue;
        for (uint32_t w = 0; w < width; ++w) it.row_ptr(int32_t(r))[w] = uint32_t(rng());
        put_all(in, it.row_ptr(int32_t(r)), width);
    }
    out.push_back(uint32_t(it.active_row_count()));
    say(out, it);
    Sent sent{uint32_t(it.num_rows), it.v_words, uint32_t(it.active_row_count()), std::vector<uint8_t>(it.packed_wire_bytes())};
    it.pack_wire_payload(sent.payload.data());
    const bool fits = rows > 0 && rows <= kMostRows && width > 0 && width <= kMostWords;
    out.push_back(fits);
    if (fits) {
        out.insert(out.end(), {sent.rows, sent.width, sent.known});
        put_all(out, sent.payload.data(), sent.payload.size());
    }
    ++(fits ? counts.made : counts.unmade);
    return sent;
}

void spoil(Sent& sent) {
    switch (any(0, 8)) {
        case 0: sent.rows = chance(4) ? uint32_t(rng()) : any(0, 9); break;
        case 1: sent.width = chance(4) ? uint32_t(rng()) : any(0, 6); break;
        case 2: sent.known = chance(4) ? uint32_t(rng()) : any(0, 9); break;
        case 3: if (!sent.payload.empty()) sent.payload.pop_back(); break;
        case 4: sent.payload.push_back(uint8_t(rng())); break;
        case 5: sent.payload.resize(any(0, 40)); break;
        case 6: if (!sent.payload.empty()) sent.payload[any(0, uint32_t(sent.payload.size() - 1))] = uint8_t(any(0, 2)); break;
        case 7: if (sent.rows && !sent.payload.empty()) sent.payload[any(0, sent.rows - 1) % sent.payload.size()] ^= 1; break;
        default: break;
    }
}

void read(const Sent& sent, Words& in, Words& out, Counts& counts) {
    in.insert(in.end(), {1u, sent.rows, sent.width, sent.known});
    put_all(in, sent.payload.data(), sent.payload.size());
    const bool head = !(sent.rows == 0u || sent.rows > kMostRows || sent.width == 0u || sent.width > kMostWords || sent.known > sent.rows);
    out.push_back(head);
    const size_t size = size_t(sent.rows) + size_t(sent.known) * sent.width * sizeof(uint32_t);
    if (head) out.push_back(uint32_t(size));
    // The other rank reads as many bytes as the header says. Here all of them have to be the message.
    StagedGrammarMasks it;
    bool taken = head && size == sent.payload.size() && it.unpack_wire_payload(int32_t(sent.rows), sent.width, sent.payload.data(), size);
    if (taken) {
        for (uint8_t flag : it.row_active) {
            if (flag > 1) { taken = false; ++counts.flags; break; }
        }
    }
    out.push_back(taken);
    if (taken) {
        out.push_back(it.v_words);
        say(out, it);
    }
    ++(taken ? counts.read : counts.refused);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in, out;
    Counts counts;
    for (long i = std::atol(argv[1]); i > 0; --i) {
        Sent sent = make(in, out, counts);
        if (!chance(3)) spoil(sent);
        read(sent, in, out, counts);
    }
    const std::string stem = "masks_diff." + std::string(argv[2]);
    const std::string name = stem + ".questions", answers = stem + ".answers";
    std::ofstream(name, std::ios::binary).write(reinterpret_cast<const char*>(in.data()), std::streamsize(in.size() * 4));
    if (std::system((std::string(argv[3]) + " < " + name + " > " + answers).c_str()) != 0) return std::puts("the program failed"), 1;
    std::ifstream file(answers, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(file)), {});
    Words got(bytes.size() / 4);
    std::memcpy(got.data(), bytes.data(), got.size() * 4);
    std::remove(name.c_str());
    std::remove(answers.c_str());
    for (size_t i = 0; i < out.size() || i < got.size(); ++i) {
        if (i >= out.size() || i >= got.size() || out[i] != got[i]) {
            std::printf("word %zu differs, of %zu and %zu\n", i, out.size(), got.size());
            return 1;
        }
    }
    std::printf("The same: %ld messages made, %ld that don't fit, %ld read, %ld refused, %ld of these for a flag that the C++ takes.\n",
        counts.made, counts.unmade, counts.read, counts.refused, counts.flags);
}
