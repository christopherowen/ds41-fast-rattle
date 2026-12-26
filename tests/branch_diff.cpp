// Compares `branch` and `routes` with the C++ that they replace, by way of the program `branch_run`. DS41 is a checkout
// of ds41-fast at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/branch_diff.cpp -o branch_diff && ./branch_diff COUNT SEED ./branch_run
//
// `History`, `Union`, `Planner` and `should_choose_linear_k8` are the C++ itself, called as in 12_step_tp4.cuh, lines
// 3606 to 3860. They count in floats, and in tokens of 2^-24, and `branch` in whole numbers of 2^-30. So where two
// trees are as good as each other, the two may choose differently: that is counted, and it is wrong if a choice was
// not that close, by 2e-6 tokens.
#include "ds41_c1_adaptive_depth.hpp"
#include "tree_judge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using namespace ds41::routing;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
float some() { return float(rng() >> 40) / float(1 << 24); }
uint32_t bits_of(float x) { uint32_t bits; std::memcpy(&bits, &x, 4); return bits; }

struct Seen { int token; bool whole; uint16_t ids[taps][ds41::kTopK]; };
struct Asked {
    std::vector<Seen> before;
    int last, n, most, ready;
    bool free, alone, tested;
    uint32_t pace, extra;
    int after[2];
    float hits[2];
    std::vector<int> token, two, three;
    std::vector<float> p, q, r;
};
float chance(int manner, float good) {
    static const float odd[] = {0.0f, -0.0f, 1.0f, 1e-30f, 1e-5f, 1 - 1e-5f, 1e-9f, 0.5f, 0.99999994f, 1.5f, -1.0f};
    if (manner == 0) return below(30) ? odd[below(11)] : NAN;
    if (manner == 1) return some();
    if (manner == 2) return 0.25f * float(below(5));
    return 1 - (1 - good) * 2 * some() * some();
}

// The drafts of `a` as the C++ has them.
struct Drafts {
    History history{};
    Planner plan{};

    explicit Drafts(const Asked& a) {
        for (const auto& row : a.before) history.commit(row.token, row.ids, row.whole ? 15 : 7);
        const int n = std::min(a.n, a.most);
        double p[8]{}, q[8]{}, r[8]{};
        for (int j = 0; j < n; ++j) {
            p[j] = a.p[j];
            q[j] = a.two[j] < 0 || a.two[j] == a.token[j] ? 0 : a.q[j];
            r[j] = a.three[j] < 0 || a.three[j] == a.token[j] || a.three[j] == a.two[j] ? 0 : a.r[j];
        }
        plan.prepare(n, p, q, r, {});
        plan.budget = {8, a.free ? 1 : 0, 1};
        plan.cost_v2 = ds41::c1::TreeCostV2Config::from_env();
        plan.kv_delta_us = a.extra;
        plan.hurdle = Rate::from(float(a.pace / 1099511.627776), 1000000);
        plan.chain[0] = history.find(a.last);
        for (int j = 0; j < plan.available; ++j) {
            plan.chain[j + 1] = history.find(a.token[j]);
            plan.alt[2 * j] = history.find(a.two[j]);
            plan.alt[2 * j + 1] = history.find(a.three[j]);
        }
    }
};

Tree of(const uint32_t* w) {
    if (!w[1]) return {int(w[0]), -1, 1, 0};
    const int b = int(w[1]) - 1;
    return {int(w[0]), b / 2 % 8, b / 16 % 2 + 1, b / 32};
}
void show(const char* name, const Tree& t) { std::printf(" %s %d,%d,%d,%d", name, t.k, t.at, t.rank, t.after); }
double tokens_of(const uint32_t* w) { return (w[3] + w[4] * 4294967296.0) / 1073741824.0; }

Asked make() {
    Asked a;
    const int pool = 6 + int(below(20));
    auto token = [&] { return below(20) ? int(below(3)) * 64 + int(below(pool)) : int(below(129280)); };
    const int near = 6 + int(below(60));
    const int rows = below(5) ? int(below(30)) : 0;
    for (int i = 0; i < rows; ++i) {
        Seen s{below(40) ? token() : -1, below(25) != 0, {}};
        for (auto& layer : s.ids)
            for (int j = 0; j < ds41::kTopK; ++j) {
                bool twice;
                do {
                    layer[j] = uint16_t(below(6) ? below(near) : below(384));
                    twice = std::find(layer, layer + j, layer[j]) != layer + j;
                } while (twice && below(300));
                if (below(2000) == 0) layer[j] = uint16_t(384 + below(100));
            }
        a.before.push_back(s);
    }
    a.n = below(3) ? 5 + int(below(4)) : int(below(9));
    a.most = below(4) ? 8 : int(below(9));
    a.last = token(), a.ready = int(below(3));
    a.free = below(8), a.alone = below(4), a.tested = below(2);
    a.pace = 21990233 + uint32_t(below(4) ? below(175921860) : below(2) * 175921859);
    a.extra = below(3) ? 0 : uint32_t(below(93001));
    const int manner = int(below(12));
    const float good = 0.3f + 0.7f * some();
    for (int j = 0; j < a.n; ++j) {
        a.token.push_back(token());
        a.two.push_back(below(12) == 0 ? -1 : below(12) == 0 ? a.token[j] : token());
        a.three.push_back(below(12) == 0 ? -1 : below(12) == 0 ? a.two[j] : token());
        a.p.push_back(chance(manner, good));
        const float rest = std::max(0.0f, 1 - a.p[j]), part = some();
        a.q.push_back(manner < 3 ? chance(manner, good) : rest * std::max(part, 1 - part));
        a.r.push_back(manner < 3 ? chance(manner, good) : (rest - a.q[j]) * some());
    }
    for (int c = 0; c < 2; ++c) a.after[c] = token(), a.hits[c] = chance(manner, good);
    return a;
}

void write(const Asked& a, Words& in) {
    in.push_back(uint32_t(a.before.size()));
    for (const auto& s : a.before) {
        in.push_back(uint32_t(s.token));
        for (int l = 0; l < taps; ++l)
            for (int j = 0; j < ds41::kTopK; ++j) in.push_back(!s.whole && l == 3 ? ~0u : s.ids[l][j]);
    }
    in.insert(in.end(), {uint32_t(a.last), uint32_t(a.most), a.free, a.alone, a.tested, a.pace, a.extra,
                         uint32_t(a.ready), uint32_t(a.after[0]), uint32_t(a.after[1]), bits_of(a.hits[0]),
                         bits_of(a.hits[1]), uint32_t(a.n)});
    for (int j = 0; j < a.n; ++j)
        in.insert(in.end(), {uint32_t(a.token[j]), bits_of(a.p[j]), uint32_t(a.two[j]), bits_of(a.q[j]),
                             uint32_t(a.three[j]), bits_of(a.r[j])});
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    std::vector<Asked> asked;
    Words in;
    for (size_t i = 0; i < count; ++i) asked.push_back(make()), write(asked[i], in);
    const std::string name = "/tmp/branch_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    size_t branches = 0, asks = 0, longer = 0, eights = 0, odd = 0, ties = 0, wrong = 0;
    double farthest = 0, off_tokens = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t out[16];
        if (std::fread(out, 4, 16, program) != 16) {
            std::printf("the program ended at case %zu\n", i);
            return 1;
        }
        const Asked& a = asked[i];
        const auto drafts = std::make_unique<Drafts>(a);
        Planner& plan = drafts->plan;
        const Judge judge{plan, drafts->history, a.pace / 1099511627776.0};
        const char* what = nullptr;
        bool tied = false;
        auto differ = [&](double better, double worse, const char* where) {
            farthest = std::max(farthest, better - worse);
            tied = true;
            if (!(better - worse <= nearly)) what = where;
        };
        // The best tree before anything is asked.
        const Plan first = plan.plan();
        const Tree t = of(first), mine = of(out);
        branches += t.at >= 0;
        if (!(t == mine)) differ(judge.worth(t, nullptr, nullptr), judge.worth(mine, nullptr, nullptr), "best");
        if (int64_t(out[2]) != judge.time(mine, nullptr)) what = "the time of best";
        off_tokens = std::max(off_tokens, std::abs(tokens_of(out) - judge.tokens(mine, nullptr)));
        // What is asked.
        const uint8_t pure[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        ds41::ytree_p28a::YTreeContTrigger ask{};
        if (a.free && std::min(a.n, a.most) >= 2)
            ask = plan.preflight(std::min(a.n, a.most), pure, a.two.data(), {}, a.ready);
        const uint32_t question = ask.should_run ? uint32_t(1 + 4 * ask.fork_depth + ask.num_cont) : 0;
        asks += question != 0;
        const uint32_t my_question = out[5];
        if (question != my_question) {
            auto value = [&](uint32_t q) {
                if (!q) return judge.worth(t, nullptr, nullptr);
                const int at = int(q - 1) / 4, more = int(q - 1) % 4;
                // As much as the first place has ready costs nothing.
                return judge.hoped(at, more, at == 0 && more <= a.ready ? 0 : 80);
            };
            differ(value(question), value(my_question), "ask");
        } else {
            // The best tree with the answer, and eight drafts instead.
            const int more = ask.should_run ? ask.num_cont : 0;
            const bool order = more && (ask.fork_depth || a.ready < more);
            float hits[2]{};
            for (int c = 0; c < more; ++c) {
                hits[c] = std::isfinite(a.hits[c]) ? std::min(1.0f, std::max(0.0f, a.hits[c])) : 0;
                plan.continuation[c] = drafts->history.find(a.after[c]);
            }
            Plan last = first;
            if (more) last = plan.plan({ask.fork_depth, more, {hits[0], hits[1]}, 80}, nullptr, !order);
            const Tree u = of(last), my = of(out + 6);
            longer += u.after > 0;
            if (!(u == my)) differ(judge.worth(u, a.after, hits), judge.worth(my, a.after, hits), "followed");
            if (int64_t(out[8]) != judge.time(my, a.after) + (order ? 80 : 0)) what = "the time of followed";
            off_tokens = std::max(off_tokens, std::abs(tokens_of(out + 6) - judge.tokens(my, hits)));
            double p[8]{}, emit = 0, ms = 1;
            for (int j = 0; j < a.n; ++j) p[j] = a.p[j];
            bool eight = false;
            const int n = std::min(a.n, a.most);
            if (a.alone && n >= 8) {
                // Of two trees that are worth the same, each side may have chosen another one. The eight drafts have to
                // be better than the one that was chosen here.
                const bool same = u == my;
                const double tokens = same ? double(last.expected_emit) : tokens_of(out + 6);
                const double time = same ? double(last.expected_ms) : out[8] / 1000.0;
                eight = ds41::c1::should_choose_linear_k8(p, n, tokens, time, plan.cost_v2, a.extra / 1000.0, nullptr,
                                                          a.tested, &emit, &ms);
                const double by = emit / ms / (tokens / time) / (a.tested ? 1 : 1.05);
                // Here a chance that is no number, or less than 0, is none. The C++ doesn't take eight drafts then.
                const bool is_odd = std::any_of(p, p + 8, [](double one) { return !(std::isfinite(one) && one >= 0); });
                odd += is_odd && out[11] == 8;
                if (is_odd) eight = out[11] == 8;
                else if (eight != (out[11] == 8) && !(std::abs(by - 1) <= nearly)) what = "eight";
                if (eight != (out[11] == 8)) tied = true;
            } else if (out[11] == 8) {
                what = "eight without them";
            }
            eights += eight;
            if (out[11] != 8 && std::memcmp(out + 6, out + 11, 20)) what = "a plan that changed";
        }
        ties += tied;
        if (what && ++wrong <= 8) {
            std::printf("case %zu: %s, n %d of %d, ready %d, free %d, %u and %u;", i, what, a.most, a.n, a.ready,
                        a.free, question, my_question);
            show("C++", t), show("mine", mine), show("last", of(out + 6));
            std::printf(" %u us, %lld\n", out[2], (long long)judge.time(mine, nullptr));
        }
    }
    pclose(program);
    std::remove(name.c_str());
    std::printf("%zu cases, %zu with a branch, %zu questions, %zu longer branches, %zu with eight drafts, %zu of them "
                "with a chance that is no number; %zu near "
                "ties chosen differently, worse by up to %.1e; tokens off by up to %.1e; %zu wrong\n", count, branches,
                asks, longer, eights, odd, ties, farthest, off_tokens, wrong);
    return wrong != 0;
}
