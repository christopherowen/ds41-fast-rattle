// Compares `copies` with the C++ that it replaces, by way of the program `copies_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/copies_diff.cpp -o copies_diff && ./copies_diff COUNT SEED ./copies_run
//
// Check both the place and the tokens. Two different places can give the same tokens.
#include "ds41_prompt_lookup.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using ds41::pld::PldResult;
using ds41::pld::PromptLookup;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }

struct Asked { size_t text, end; PldResult is; };
Words in;
std::vector<Words> texts;    // what each has in the end
std::vector<size_t> dropped; // tokens of the prompt that are too old
std::vector<Asked> asked;
size_t found = 0, tokens_found = 0, longest = 0, far = 0;

// Tokens that repeat: few kinds, or whole parts of the text again.
void more(Words& text, size_t count, uint32_t kinds) {
    const size_t start = text.size();
    while (text.size() < start + count) {
        if (!text.empty() && below(3) == 0) {
            size_t from = below(4) ? text.size() - 1 - below(std::min<size_t>(text.size(), 400)) : below(text.size());
            for (size_t left = 1 + below(90); left && text.size() < start + count; --left) text.push_back(text[from++]);
        } else {
            text.push_back(below(50) ? uint32_t(below(kinds)) : uint32_t(below(129280)));  // The model has no others.
        }
    }
}

void list(const uint32_t* some, size_t count) {
    in.push_back(uint32_t(count));
    in.insert(in.end(), some, some + count);
}

void look(PromptLookup& index, const Words& text) {
    const uint32_t most = below(6) ? 1 + uint32_t(below(8)) : uint32_t(below(12));
    PldResult is;
    if (below(2)) {
        in.insert(in.end(), {2, most});
        is = index.propose(int(most));
    } else {
        // The end of the text with some drafts after it, or a part of the text, or anything.
        Words tail(text.end() - std::min<size_t>(text.size(), below(70)), text.end());
        switch (below(4)) {
            case 0: for (size_t left = below(8); left; --left) tail.push_back(uint32_t(below(5))); break;
            case 1:
                if (!text.empty()) {
                    // The oldest tokens are the ones that the C++ is about to forget.
                    size_t from = below(3) ? below(text.size()) : below(std::min<size_t>(text.size(), 9000));
                    tail.assign(text.begin() + from, text.begin() + std::min<size_t>(text.size(), from + below(80)));
                }
                break;
            case 2: tail.clear(); for (size_t left = below(9); left; --left) tail.push_back(uint32_t(below(3))); break;
            default: break;
        }
        in.insert(in.end(), {1, most});
        list(tail.data(), tail.size());
        is = index.propose_for_tail(reinterpret_cast<const int32_t*>(tail.data()), tail.size(), int(most));
    }
    asked.push_back({texts.size(), text.size(), is});
    found += is.count > 0; tokens_found += is.count; longest += is.match_len == 64; far += is.distance > 60000;
}

// Start below one group. Complete the group and then give it a successor,
// with separate appends so that an empty lookup has to grow in place.
void first_group() {
    auto index = std::make_unique<PromptLookup>();
    Words text{1, 2, 3};
    list(text.data(), text.size());
    for (auto token : text) index->append(int32_t(token));
    in.push_back(9);
    const auto append = [&](const Words& more) {
        in.push_back(0);
        list(more.data(), more.size());
        for (auto token : more) {
            text.push_back(token);
            index->append(int32_t(token));
        }
    };
    const int32_t tail[] = {1, 2, 3, 4};
    const auto ask = [&]() {
        in.insert(in.end(), {1, 8, 4, 1, 2, 3, 4});
        const auto is = index->propose_for_tail(tail, 4, 8);
        asked.push_back({texts.size(), text.size(), is});
        found += is.count > 0;
        tokens_found += is.count;
    };
    ask();
    append({4});
    ask();
    append({5});
    ask();
    append({1, 2, 3, 4});
    ask();
    append({6});
    ask();
    texts.push_back(std::move(text));
}

void play(bool wide) {
    static const uint32_t kinds[] = {1, 2, 3, 5, 20, 300, 129280};
    const uint32_t some = kinds[below(7)];
    auto index = std::make_unique<PromptLookup>();
    Words text;
    more(text, wide ? 60000 + below(20000) : below(5) ? below(3000) : below(8), some);
    list(text.data(), text.size());
    const size_t old = text.size() > 65536 ? text.size() - 65536 : 0;
    index->append_batch(reinterpret_cast<const int32_t*>(text.data()) + old, text.size() - old);
    text.erase(text.begin(), text.begin() + old);
    const size_t steps = wide ? 1500 : below(60);
    in.push_back(uint32_t(steps));
    for (size_t left = steps; left; --left) {
        if (below(2)) {
            const size_t start = text.size();
            more(text, below(9), some);
            in.push_back(0);
            list(text.data() + start, text.size() - start);
            for (size_t at = start; at < text.size(); ++at) index->append(int32_t(text[at]));
        } else {
            look(*index, text);
        }
    }
    texts.push_back(std::move(text));
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    first_group();
    for (size_t i = 0; i < count; ++i) play(i % 50 == 0);
    const std::string name = "/tmp/copies_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(3 * asked.size() + 1);
    got.resize(std::fread(got.data(), 4, got.size(), program));
    const int status = pclose(program);
    std::remove(name.c_str());
    size_t wrong = got.size() != 3 * asked.size() || status;
    for (size_t i = 0; i < asked.size() && 3 * i + 2 < got.size(); ++i) {
        const Words& text = texts[asked[i].text];
        const PldResult& is = asked[i].is;
        const uint32_t from = got[3 * i], some = got[3 * i + 1], matched = got[3 * i + 2];
        // The C++ gives the distance back from the end at the time of the question.
        const size_t end = asked[i].end;
        const size_t expected = is.count ? end - is.distance : 0;
        bool same = from == expected && some == is.count && matched == is.match_len && size_t(from) + some <= end;
        for (uint32_t j = 0; same && j < some; ++j) same = int32_t(text[from + j]) == is.tokens[j];
        if (!same && wrong++ < 5)
            std::printf("question %zu: %u tokens from %u with %u the same, expected %d from %zu with %d\n",
                        i, some, from, matched, is.count, expected, is.match_len);
    }
    std::printf("%zu texts, %zu questions: %zu copies with %zu tokens, %zu of them with 64 the same, %zu from far back; "
                "exit %d: %zu wrong\n",
                texts.size(), asked.size(), found, tokens_found, longest, far, status, wrong);
    return wrong != 0;
}
