// Compares `cut` with the adaptive policy of include/ds41_prefill_slice.hpp.
//
//   bazel build //tests/cut_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include tests/cut_diff.cpp -o cut_diff
//   ./cut_diff 20000 1 bazel-bin/tests/cut_run/cut_run
//
// Each round runs a prompt chunk by chunk and piece by piece, with random times, as the step does. `cut` counts whole
// microseconds and the C++ has doubles, so the C++ gets the costs that `cut` has before each question. What both learn
// may differ by the rounding. A decision may differ in these cases only, which are counted:
//
//   - the C++ decides as `cut` does if its time is changed by 50 microseconds;
//   - the C++ goes on to layer 15 and is late, and `cut` stops before 13;
//   - the C++ waits for a chunk without a tail that can't stop anymore, because it counts a tenth of a layer for its end.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds41_prefill_slice.hpp"

namespace ps = ds41::prefill_slice;

struct Question {
    uint32_t kind, a, b, c, d, e, f, g, h, i, j, k;
};
struct Answer {
    uint64_t answer, layer, tail, start, decode, stop;
};

static ps::Config config_of(const Question& q) {
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    cfg.min_rows = int(q.a);
    cfg.grace_ms = int(q.b / 1000);
    return cfg;
}
static ps::Chunk chunk_of(const Question& q) {
    ps::Chunk k{};
    k.rows = int(q.a);
    k.first = q.b == 1;
    k.last = q.c == 1;
    k.next_rows = int(q.d);
    return k;
}
static ps::CostModel costs_of(const Answer& a) {
    ps::CostModel cost{};
    cost.layer_ms_16k = double(a.layer) / 1000;
    cost.tail_ms = double(a.tail) / 1000;
    cost.start_ms = double(a.start) / 1000;
    cost.decode_ms = double(a.decode) / 1000;
    cost.overhead_ms = double(a.stop) / 1000;
    return cost;
}

// As `next_cuts` in src/engine/12_step_tp4.cuh.
static int cut_of(const ps::Config& cfg, const ps::CostModel& cost, const Question& q, double more) {
    const ps::Chunk k = chunk_of(q);
    if (ps::in_grace(cfg, cost, int(q.e), k, double(q.i) / 1000 - more)) return 0;
    const uint32_t cuts = ps::plan_cut(cfg, cost, int(q.e), k, int(q.f), double(q.g) / 1000 + more, q.h == 1);
    return cuts ? __builtin_ctz(cuts) : 0;
}
// As `hold_prefill` there.
static bool hold_of(const ps::Config& cfg, const ps::CostModel& cost, const Question& q, int held, double more) {
    const ps::Chunk k = chunk_of(q);
    return q.f > 0 && k.rows >= cfg.min_rows && !ps::in_grace(cfg, cost, int(q.e), k, double(q.i) / 1000 - more) &&
           ps::hold_for_decode(cfg, cost, int(q.e), k, q.g == 0 ? 0.0 : double(q.g) / 1000 + more, held, q.h == 1);
}
static double until(const ps::CostModel& cost, const Question& q, int to) {
    double ms = 0;
    for (int layer = int(q.e); layer < to; layer = layer == 0 ? ps::kMinCutLayer : layer + 1) ms += ps::piece_ms(cost, layer, chunk_of(q));
    return ms;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "cut_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    std::mt19937_64 random(std::strtoull(argv[2], nullptr, 10));
    auto below = [&](uint64_t n) { return static_cast<uint32_t>(random() % n); };

    std::vector<Question> asked;
    for (long round = 0; round < rounds; ++round) {
        if (round % 50 == 0)
            asked.push_back({0, below(2) ? 2048 : 1025 + below(4000), 1000 * (below(3) ? below(5000) : 0), 0, 0, 0, 0, 0, 0, 0, 0, 0});
        const uint32_t most = below(2) ? 16384 : below(2) ? 2048 : 1024 + below(20000);
        uint32_t left = 1 + below(below(2) ? 60000 : 8000), since = 0;
        bool first = true;
        const double speed = 0.2 + double(below(300)) / 100;
        while (left > 0) {
            const uint32_t rows = std::min(left, most), after = left - rows;
            uint32_t layer = 0;
            for (;;) {
                Question q{1, rows, first, after == 0, after, layer, below(6) ? 1 + below(8) : 0, 0, below(2), since, 0, 0};
                q.g = below(8) == 0 ? 0 : below(below(2) ? 400000 : 1500000);
                if (below(3) == 0) {
                    Question wait = q;
                    wait.kind = 2;
                    asked.push_back(wait);
                }
                asked.push_back(q);
                // The answer isn't known yet, so it stops anywhere that is allowed.
                const bool tail = after < 2541;
                uint32_t to = layer + 1 + below(below(2) ? 2 : 20);
                to = std::max(to, 2u);
                if (to == 14) to = 15;
                if (to > 20 || (to == 20 && !tail)) to = 0;
                const double ms = (double((to ? to : 20) - layer) * 55 * rows / 16384 + (layer == 0 && first ? 50 : 0) + (to == 0 && tail ? 150 : 0))
                    * speed * (0.8 + double(below(40)) / 100) * (below(40) ? 1 : 10);
                const uint32_t us = uint32_t(ms * 1000);
                asked.push_back({3, rows, first, after == 0, after, layer, to, us, 0, 0, 0, 0});
                since += us;
                if (to == 0) break;
                asked.push_back({5, below(5000), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
                if (below(2)) asked.push_back({4, below(8) ? 20000 + below(20000) : below(200000), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
                layer = to;
            }
            first = false;
            left = after;
        }
    }

    const std::string stem = "cut_diff." + std::string(argv[2]);
    std::ofstream(stem + ".in", std::ios::binary)
        .write(reinterpret_cast<const char*>(asked.data()), std::streamsize(asked.size() * sizeof(Question)));
    const std::string command = std::string(argv[3]) + " < " + stem + ".in > " + stem + ".out";
    if (std::system(command.c_str()) != 0) {
        std::fprintf(stderr, "the program failed\n");
        return 1;
    }
    std::vector<Answer> got(asked.size() + 1);
    std::ifstream file(stem + ".out", std::ios::binary);
    file.read(reinterpret_cast<char*>(got.data()), std::streamsize(got.size() * sizeof(Answer)));
    if (size_t(file.gcount()) != asked.size() * sizeof(Answer)) {
        std::fprintf(stderr, "%ld bytes, and not %zu\n", long(file.gcount()), asked.size() * sizeof(Answer));
        return 1;
    }

    long cuts = 0, stops = 0, holds = 0, waits = 0, notes = 0, rounded = 0, late = 0, ends = 0;
    double worst = 0, most_late = 0;
    ps::Config cfg{};
    int held = 0;
    for (size_t at = 0; at < asked.size(); ++at) {
        const Question& q = asked[at];
        const Answer& a = got[at];
        auto wrong = [&](const char* what, double want) {
            std::fprintf(stderr, "question %zu, %s: %llu, and the C++ has %g. rows %u first %u last %u next %u from %u to/decoders %u "
                         "us/slack %u flag %u since %u\n", at, what, (unsigned long long)a.answer, want, q.a, q.b, q.c, q.d, q.e, q.f, q.g, q.h, q.i);
            return 1;
        };
        if (q.kind == 0) {
            cfg = config_of(q);
            held = 0;
            continue;
        }
        ps::CostModel cost = costs_of(got[at - 1]);
        if (q.kind == 1) {
            ++cuts;
            const int mine = int(a.answer), theirs = cut_of(cfg, cost, q, 0);
            stops += mine != 0;
            if (mine == theirs) continue;
            const double budget = ps::prefill_budget_ms(cost, double(q.g) / 1000);
            if (mine == cut_of(cfg, cost, q, 0.05) || mine == cut_of(cfg, cost, q, -0.05)) {
                ++rounded;
            } else if (theirs == 15 && mine == 13 && until(cost, q, 13) <= budget + 0.05 && until(cost, q, 15) > budget) {
                ++late;
                most_late = std::max(most_late, until(cost, q, 15) - budget);
            } else {
                return wrong("stop", theirs);
            }
        } else if (q.kind == 2) {
            ++holds;
            const bool mine = a.answer == 1, theirs = hold_of(cfg, cost, q, held, 0);
            waits += mine;
            if (mine != theirs) {
                if (mine == hold_of(cfg, cost, q, held, 0.05) || mine == hold_of(cfg, cost, q, held, -0.05)) ++rounded;
                else if (theirs && q.e == 19 && !ps::has_decoder_tail(chunk_of(q))) ++ends;
                else return wrong("wait", theirs);
            }
            held = mine ? held + 1 : 0;
            if (held > 2) return wrong("a third wait", 0);
        } else {
            ++notes;
            if (q.kind == 4) {
                cost.note_decode(double(q.a) / 1000);
            } else if (q.kind == 5) {
                cost.note_overhead(double(q.a) / 1000);
            } else {
                // As `finish_slice` in 12_step_tp4.cuh, but layers that took less than they should count as no start.
                const double ms = double(q.g) / 1000;
                const int to = q.f ? int(q.f) : ps::kMaxCutLayer;
                if (q.f == 0 && ps::has_decoder_tail(chunk_of(q))) {
                    if (q.c == 1 && q.e == 20) cost.note_tail(ms);
                } else if (q.e == 0 && q.b == 1) {
                    cost.note_start(std::max(0.0, ms - to * cost.layer_ms(int(q.a))));
                } else {
                    cost.note_slice(int(q.a), to - int(q.e), ms);
                }
            }
            const double off = std::max({std::fabs(cost.layer_ms_16k - double(a.layer) / 1000), std::fabs(cost.tail_ms - double(a.tail) / 1000),
                                         std::fabs(cost.start_ms - double(a.start) / 1000), std::fabs(cost.decode_ms - double(a.decode) / 1000),
                                         std::fabs(cost.overhead_ms - double(a.stop) / 1000)});
            worst = std::max(worst, off);
            if (off > 0.01) return wrong("cost", off);
        }
    }
    std::printf("All explained: %ld pieces, %ld of them with a stop; %ld times to wait or not, %ld waits; %ld costs, off by %.4f ms at "
                "most. %ld differ by rounding; %ld times the C++ is late at layer 15, by up to %.1f ms; %ld times it waits for an end\n",
                cuts, stops, holds, waits, notes, worst, rounded, late, most_late, ends);
    return 0;
}
