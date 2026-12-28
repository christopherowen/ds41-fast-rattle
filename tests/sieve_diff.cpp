// Compares `sieve` and `mover/src/passes/weigh.rs` with include/ds41_sampler.hpp: what a request's `temperature`, `top_p`,
// `top_k` and `min_p` come to, and the token of a row. DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   rustc --edition 2024 -O tests/weighed.rs -o weighed
//   g++ -std=c++17 -O2 -I$DS41/include tests/sieve_diff.cpp -o diff && ./diff COUNT SEED PROGRAM
// PROGRAM is sieve_run. The numbers come as the front lets them through: a temperature of 0 or more, a `top_p` above 0 and at
// most 1, and a `min_p` from 0 to 1.
#include "ds41_sampler.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>

namespace {
using Words = std::vector<uint32_t>;
constexpr int32_t kVocabulary = 129280;

std::mt19937_64 rng;
uint64_t below(uint64_t most) { return std::uniform_int_distribution<uint64_t>(0, most - 1)(rng); }
bool chance(int of) { return below(of) == 0; }
uint32_t bits_of(float value) { uint32_t bits; std::memcpy(&bits, &value, 4); return bits; }
float of_bits(uint32_t bits) { float value; std::memcpy(&value, &bits, 4); return value; }

// Of the numbers from 0 to 1: plain ones, all bits, and those at a limit.
float part() {
    static const float odd[] = {1.0f, 0.99999994f, 0.5f, 1e-30f, 1.17549435e-38f, 1.4e-45f, 0x1p-76f, 0x1p-77f, 0x1p-78f, 0.05f, 0.95f};
    if (chance(3)) return odd[below(11)];
    return chance(2) ? of_bits(uint32_t(1 + below(1065353216))) : float(1 + below(1 << 24)) / float(1 << 24);
}
float heat() {
    static const float odd[] = {0.0f, 1.0f, 0.6f, 2.0f, 0x1p-20f, 0x1.fffffep-21f, 0x1.000002p-20f, 1.4e-45f, 1e-10f};
    return chance(2) ? odd[below(9)] : chance(4) ? of_bits(uint32_t(below(0x7F800000))) : float(1 + below(2000)) / 1000.0f;
}

Words told(const std::string& program, const Words& in) {
    const std::string name = "/tmp/sieve_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) std::exit(2);
    FILE* out = popen((program + " < " + name).c_str(), "r");
    if (!out) std::exit(2);
    Words got; uint32_t part[4096];
    while (const size_t count = std::fread(part, 4, 4096, out)) got.insert(got.end(), part, part + count);
    const int status = pclose(out);
    std::remove(name.c_str());
    if (status) { std::printf("%s ends with %d\n", program.c_str(), status); std::exit(1); }
    return got;
}

struct Row { bool bad; int32_t token; };
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words questions, answers;
    for (size_t i = 0; i < count; ++i) {
        ds41::SampleParams all;
        all.temperature = heat(); all.top_p = part(); all.min_p = chance(2) ? 0.0f : part();
        all.top_k = int32_t(chance(2) ? 0 : chance(2) ? below(4) : below(kVocabulary));
        questions.insert(questions.end(), {0u, bits_of(all.temperature), bits_of(all.top_p), uint32_t(all.top_k), bits_of(all.min_p)});
        const auto filter = ds41::take_filter(all, kVocabulary);
        answers.insert(answers.end(), {bits_of(all.temperature), uint32_t(filter.on())});
        if (filter.on()) answers.insert(answers.end(), {bits_of(filter.top_p), uint32_t(filter.top_k), bits_of(filter.min_p)});
        else answers.insert(answers.end(), {0u, 0u, 0u});
    }

    // Rows. What the ranks draw without a filter is the winner of the same race among all tokens.
    Words rows, parts;
    std::vector<Row> wanted;
    size_t faulty = 0, refused = 0, kept = 0, others = 0, none = 0, whole = 0;
    std::vector<ds41::RankedToken> room;
    for (size_t i = 0; i < count; ++i) {
        const bool large = chance(400);
        const int32_t vocabulary = large ? kVocabulary : int32_t(1 + below(chance(3) ? 5 : 300));
        whole += large;
        const int steps = int(1 + below(60)), kind = int(below(4));
        std::vector<float> logits(static_cast<size_t>(vocabulary));
        std::normal_distribution<float> normal(0.0f, 5.0f);
        for (float& it : logits)
            it = kind == 0 ? float(int(below(steps)) - steps / 2) * 0.25f : kind == 1 ? normal(rng) : kind == 2 ? 3.0f - float(below(2)) * 1e-6f
               : of_bits(uint32_t(below(1u << 31)) & (chance(3) ? 0x7F7FFFFFu : 0x427FFFFFu)) * (chance(2) ? 1.0f : -1.0f);
        for (float& it : logits) if (!std::isfinite(it)) it = 1.0f;
        if (chance(30)) { static const float odd[] = {NAN, INFINITY, -INFINITY}; logits[below(vocabulary)] = odd[below(3)]; }
        Words mask;
        const bool masked = chance(3);
        if (masked) {
            const int rare = chance(8) ? 1 << 30 : int(1 + below(20));
            mask.resize((size_t(vocabulary) + 31) / 32);
            for (int32_t v = 0; v < vocabulary; ++v) if (chance(rare)) mask[v >> 5] |= 1u << (v & 31);
        }
        ds41::SampleParams all;
        do {
            all = {};
            all.temperature = chance(10) ? heat() : float(1 + below(2000)) / 1000.0f;
            if (chance(2)) all.top_p = part();
            if (chance(2)) all.min_p = part();
            if (chance(2)) all.top_k = int32_t(1 + below(vocabulary + 3));
            all.seed = rng();
        } while ([&] { auto it = all; return !ds41::take_filter(it, kVocabulary).on(); }());
        const auto filter = ds41::take_filter(all, kVocabulary);
        const uint64_t position = below(1 << 20);
        const ds41::TokenRace race{all.seed, position, 1.0 / static_cast<double>(all.temperature)};
        room.clear();
        for (int32_t v = 0; v < vocabulary; ++v) if (std::isfinite(logits[v])) room.push_back({logits[v], v, 0});
        ds41::FilteredDraw own = race.winner(room);
        if (masked && own.token >= 0 && !(mask[own.token >> 5] >> (own.token & 31) & 1)) own = {};
        const auto draw = ds41::draw_filtered(logits.data(), vocabulary, masked ? mask.data() : nullptr, race, filter, own, room);
        wanted.push_back({draw.bad, draw.token});
        faulty += draw.bad; refused += own.token < 0;
        ++(draw.bad ? none : draw.token < 0 ? none : draw.token == own.token ? kept : others);
        const uint32_t may = own.token >= 0;
        rows.insert(rows.end(), {uint32_t(vocabulary), bits_of(filter.top_p), uint32_t(filter.top_k), bits_of(filter.min_p),
            uint32_t(all.seed), uint32_t(all.seed >> 32), uint32_t(position), bits_of(all.temperature), masked, may, may ? uint32_t(own.token) : 0u});
        for (const float it : logits) rows.push_back(bits_of(it));
        rows.insert(rows.end(), mask.begin(), mask.end());
        parts.insert(parts.end(), {bits_of(filter.top_p), may, may ? uint32_t(own.token) : 0u});
    }
    const Words said = told("./weighed", rows);
    size_t at = 0;
    for (size_t i = 0; i < count; ++i) {
        questions.insert(questions.end(), {1u, parts[3 * i], parts[3 * i + 1]});
        if (parts[3 * i + 1]) questions.push_back(parts[3 * i + 2]);
        const auto take = [&](size_t words) { while (words--) questions.push_back(at < said.size() ? said[at++] : 0u); };
        take(3); take(1); if (questions.back() == 1) take(2);
        take(1); if (questions.back() == 1) take(5);
        const bool some = !wanted[i].bad && wanted[i].token >= 0;
        answers.insert(answers.end(), {uint32_t(some), some ? uint32_t(wanted[i].token) : 0u});
    }
    const Words got = told(argv[3], questions);
    size_t wrong = (at != said.size()) + (got.size() != answers.size());
    for (size_t i = 0; i < std::min(got.size(), answers.size()); ++i) if (got[i] != answers[i] && wrong++ < 5) {
        if (i < 5 * count) std::printf("question %zu, word %zu: %u and not %u\n", i / 5, i % 5, got[i], answers[i]);
        else std::printf("row %zu, word %zu: %u and not %u\n", (i - 5 * count) / 2, i % 2, got[i], answers[i]);
    }
    std::printf("%zu settings and %zu rows, %zu of them with the whole vocabulary: %zu rows give the token that they give without a filter, "
                "%zu another one, and %zu none, %zu for a fault. The grammar refuses the token of %zu. %zu wrong\n",
                count, count, whole, kept, others, none, faulty, refused, wrong);
    return wrong != 0;
}
