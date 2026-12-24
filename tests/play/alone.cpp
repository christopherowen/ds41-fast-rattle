// Says what the toy model gives to a prompt, for tests that are no C++.
//
//     g++ -std=c++17 -O2 tests/play/alone.cpp -o alone
//     echo WORDS MOST STOP LOW HIGH TEMPERATURE TOP_P TOP_K TOKEN... | ./alone
//
// A line has how many tokens the model has, how many a request may get, the token that ends a text, the five words of
// its sample as in the pipes of `mover/README.md`, and the prompt. The answer is a line with the tokens, with the last
// one.
//
// If a `:` and more tokens follow, the model is to say these. Then the line has the sum of all ranks before each of
// them, and the token. A mover whose pack has these numbers says them after this prompt, and after no other.
#include "model.hpp"

#include <iostream>
#include <sstream>
#include <string>

int main() {
    std::ios::sync_with_stdio(false);
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream from(line);
        play::u32 words = 0, most = 0, stop = 0, token = 0;
        play::Sample sample{};
        from >> words >> most >> stop;
        for (play::u32 &word : sample) from >> word;
        play::Alone model;
        while (from >> token) model.add(token);
        from.clear();
        char sign = 0;
        if (from >> sign) {
            for (; from >> token; model.add(token)) std::cout << model.sum(sample) << ' ' << token << ' ';
            std::cout << std::endl;
            continue;
        }
        if (words == 0 || model.size() == 0) { std::cerr << "a line without a model or a prompt\n"; return 1; }
        for (token = stop + 1; most > 0 && token != stop; --most) {
            token = model.next(sample, words);
            std::cout << token << ' ';
            model.add(token);
        }
        std::cout << std::endl;
    }
}
