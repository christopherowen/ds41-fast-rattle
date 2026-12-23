// Compares `guess` with the C++ that it replaces, by way of the program `guess_run`. DS41 is a checkout of ds41-fast at
// the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/guess_diff.cpp -o guess_diff && ./guess_diff COUNT SEED ./guess_run
//
// `TageRasPredictor` is the C++ itself, called as in 12_step_tp4.cuh, lines 348 to 351 and 2583 to 2620: the prompt,
// each token after it, and `query_draft`. As in the engine, nobody gives it the words of the tokens, so it knows of no
// brackets. All drafts have to be the same.
#include "ds41_tage_ras.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }

// A text that says some things again, with a few changes.
std::vector<int32_t> write(size_t length) {
    static const int32_t sizes[] = {2, 5, 40, 3000, 129280};
    const int32_t words = sizes[below(5)];
    const size_t change = 8 + below(200), again = 2 + below(12);
    std::vector<int32_t> text;
    while (text.size() < length) {
        if (text.empty() || below(again) == 0) {
            for (size_t i = 1 + below(30); i > 0; --i) text.push_back(int32_t(below(words)));
            continue;
        }
        size_t from = below(text.size());
        if (below(3)) from = below(1 + std::min<size_t>(text.size() - 1, 40));
        for (size_t i = 5 + below(120); i > 0 && from < text.size(); --i, ++from)
            text.push_back(below(change) ? text[from] : int32_t(below(words)));
    }
    text.resize(length);
    return text;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    std::vector<uint32_t> in, want;
    size_t answers = 0, some = 0, drafts = 0;
    auto tables = std::make_unique<ds41::tage_ras::TageRasPredictor>(ds41::tage_ras::TageRasConfig{});
    for (size_t i = 0; i < count; ++i) {
        const auto text = write(1 + below(below(8) ? 1500 : 20000));
        const size_t prompt = 1 + below(text.size()), most = below(6) ? 8 : below(12);
        in.insert(in.end(), {uint32_t(prompt), uint32_t(text.size()), uint32_t(most)});
        in.insert(in.end(), text.begin(), text.end());
        tables->reset_all();
        for (size_t at = prompt; at <= text.size(); ++at) {
            if (at == prompt) tables->on_tokens_committed(0, text.data(), prompt);
            else tables->on_tokens_committed(0, &text[at - 1], 1);
            const auto told = tables->query_draft(0, int32_t(most), 0.0f);
            const bool used = told.bypass_dspark && told.length >= 2;
            want.push_back(used ? uint32_t(told.length) : 0);
            if (used) want.insert(want.end(), told.tokens, told.tokens + told.length);
            ++answers, some += used, drafts += used ? size_t(told.length) : 0;
        }
    }
    const std::string name = "/tmp/guess_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    std::vector<uint32_t> got(want.size() + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    pclose(program);
    std::remove(name.c_str());
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const bool same = got.size() == want.size() && at == want.size();
    if (!same) std::printf("word %zu of %zu differs (%zu came)\n", at, want.size(), got.size());
    std::printf("%zu texts, %zu answers, %zu of them with drafts, %zu drafts: %s\n", count, answers, some, drafts,
                same ? "all the same" : "NOT the same");
    return !same;
}
