// Says what the toy model gives to a prompt, for tests that are no C++.
//
//     g++ -std=c++17 -O2 tests/play/alone.cpp -o alone
//     echo WORDS MOST STOP LOW HIGH TEMPERATURE TOP_P TOP_K MIN_P TOKEN... | ./alone
//
// A line has how many tokens the model has, how many a request may get, the token that ends a text, the three words of
// its sample and the three of its filter as in the pipes of `mover/README.md`, and the prompt. The answer is a line with the tokens, with the last
// one.
//
// `@HIGH,WIDE,FILE` in a prompt is a picture of so many patches. The file has the red, green and blue of all its pixels,
// line by line, each as a byte.
//
// If a `:` and more tokens follow, the model is to say these. Then the line has the sum of all ranks before each of
// them, and the token. A mover whose pack has these numbers says them after this prompt, and after no other.
#include "forms.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>

using play::u32;
using play::u64;

// The numbers that the image model reads: patch by patch, and each has all of its red first.
play::List patches_of(const std::string &file, u32 high, u32 wide) {
    std::ifstream from(file, std::ios::binary);
    const std::string pixels{std::istreambuf_iterator<char>(from), {}};
    const u32 side = play::kPatchSide, line = 3 * side * wide;
    play::List out;
    if (pixels.size() != (size_t)line * side * high) return out;
    for (u32 patch = 0; patch < high * wide; ++patch) {
        for (u32 at = 0; at < play::kPatch; ++at) {
            const u32 color = at / (side * side), y = patch / wide * side + at / side % side, x = patch % wide * side + at % side;
            const float number = ((play::u8)pixels[(size_t)line * y + 3 * x + color] / 255.0f - 0.5f) / 0.5f;
            u32 bits;
            memcpy(&bits, &number, 4);
            out.push_back(bits);
        }
    }
    return out;
}

// Adds a word of the prompt.
bool add(play::Alone &model, const std::string &word) {
    if (word[0] != '@') { model.add(std::stoul(word)); return true; }
    u32 high = 0, wide = 0;
    int end = 0;
    if (sscanf(word.c_str(), "@%u,%u,%n", &high, &wide, &end) != 2 || end == 0) return false;
    const play::List patches = patches_of(word.substr(end), high, wide);
    if (patches.empty()) return false;
    const u64 hash = play::picture_hash(high, wide, patches);
    for (u32 row = 0; row < play::picture_rows(high, wide); ++row) model.add(play::kImage, hash, row);
    return true;
}

int main() {
    std::ios::sync_with_stdio(false);
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream from(line);
        play::u32 words = 0, most = 0, stop = 0, token = 0;
        play::Sample sample{};
        from >> words >> most >> stop;
        for (play::u32 &word : sample) from >> word;
        play::Filter filter{};
        for (play::u32 &word : filter) from >> word;
        const bool filters = sample[2] != 0 && filter != play::Filter{0x3f800000, 0, 0};
        play::Alone model;
        std::string word;
        while (from >> word && word != ":") {
            if (!add(model, word)) { std::cerr << "no picture: " << word << "\n"; return 1; }
        }
        if (word == ":") {
            for (; from >> token; model.add(token)) std::cout << model.sum(sample) << ' ' << token << ' ';
            std::cout << std::endl;
            continue;
        }
        if (words == 0 || model.size() == 0) { std::cerr << "a line without a model or a prompt\n"; return 1; }
        for (token = stop + 1; most > 0 && token != stop; --most) {
            token = model.next(sample, words);
            if (filters) token = play::weigh(model.sum(sample), token, nullptr, filter, words, 0).token;
            std::cout << token << ' ';
            model.add(token);
        }
        std::cout << std::endl;
    }
}
