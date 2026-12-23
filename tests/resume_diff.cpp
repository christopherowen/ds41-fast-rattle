// Compares `resume` with include/ds41_prefix_resume.hpp and include/ds41_l20_ckpt.hpp on random slots, prompts and
// checkpoints.
//
//   bazel build //tests/resume_run
//   g++ -std=c++17 -O2 -I<ds41-fast>/include tests/resume_diff.cpp -o resume_diff
//   ./resume_diff 200000 1 bazel-bin/tests/resume_run/resume_run
//
// One difference is meant. Where neither the rest nor all rows in equal parts keep each chunk large enough, `resume`
// gives half of a whole chunk and the rest to the first one. The C++ divides all rows by the count of chunks, and
// then the last chunk can be too small, so it refuses some continuations that `resume` allows. They are counted.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ds41_l20_ckpt.hpp"
#include "ds41_prefix_resume.hpp"

namespace l20 = ds41::l20_ckpt;
namespace pr = ds41::prefix_resume;

struct Op {
    uint32_t kind, a, b, c, d;
};

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "resume_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    std::mt19937_64 random(std::strtoull(argv[2], nullptr, 10));
    auto below = [&](int64_t n) { return static_cast<int32_t>(random() % static_cast<uint64_t>(n)); };
    // Near a multiple of `step`, or anywhere.
    auto place = [&](int32_t most, int32_t step) {
        int32_t v = below(most) + 1;
        if (below(2)) v = v / step * step + (below(3) ? 0 : below(5) - 2);
        return std::min(std::max(v, 1), most);
    };

    std::vector<Op> ops;
    std::vector<uint32_t> want;
    std::vector<uint8_t> refused; // Per word: 1 where the C++ refuses because of the chunks.
    auto put = [&](uint32_t v, uint8_t why = 0) { want.push_back(v); refused.push_back(why); };
    long plans[3] = {}, allowed = 0, small = 0, large_two = 0, restarts = 0, listed = 0;
    auto put_wide = [&](int64_t v) {
        put(uint32_t(uint64_t(v)));
        put(uint32_t(uint64_t(v) >> 32));
    };

    for (long round = 0; round < rounds; ++round) {
        static const int32_t chunks[] = {2688, 4096, 8192, 8192, 16384, 3072, 1024, 2560, 8000};
        const int32_t chunk = chunks[below(9)];
        pr::DispatchThresholds th;
        th.sp_min_m = below(3) ? 640 : 256 + below(4000);
        th.pp_min_m = below(3) ? 1025 : 1025 + below(4000);
        th.kernel_min_m = below(3) ? 1025 : 1025 + below(6000);
        ops.push_back({0, uint32_t(chunk), uint32_t(th.sp_min_m), uint32_t(th.pp_min_m), uint32_t(th.kernel_min_m)});
        pr::Provenance known;
        auto put_known = [&] {
            put(uint32_t(known.strict_end));
            put(uint32_t(known.relaxed_end));
            put(known.strict_frozen);
        };
        put_known();

        // A prompt in chunks, often as the engine runs it, and sometimes a later one from a checkpoint.
        int32_t held = 0;
        for (int turn = below(3); turn >= 0; --turn) {
            const int32_t prompt = held + place(6 * chunk, chunk);
            while (held < prompt) {
                const int32_t rows = std::min(prompt - held, below(8) ? chunk : place(chunk, 128));
                const bool as_full = below(8) != 0;
                known.observe_prefill_chunk(held, rows, prompt, chunk, th, as_full);
                ops.push_back({2, uint32_t(held), uint32_t(rows), uint32_t(prompt), as_full});
                put_known();
                held += rows;
            }
            if (turn) {
                held = place(held, below(2) ? chunk : 128);
                known.adopt_checkpoint(held);
                ops.push_back({1, uint32_t(held), 0, 0, 0});
                put_known();
            }
        }

        for (int n = 0; n < 6; ++n) {
            pr::Inputs in;
            in.chunk = chunk;
            in.donor_len = held;
            in.lcp = below(3) ? place(held, 128) : held;
            in.prompt_len = below(20) ? in.lcp + below(3 * chunk) : place(held, 128);
            in.prov = known;
            in.disp = th;
            ops.push_back({3, uint32_t(in.prompt_len), uint32_t(in.lcp), uint32_t(in.donor_len), 0});
            const pr::Plan answers[3] = {pr::plan_cone(in), pr::plan_strict(in), pr::plan_best(pr::kLevelCone, in)};
            for (int i = 0; i < 3; ++i) {
                const pr::Plan& p = answers[i];
                plans[i] += p.found;
                put(p.found);
                put(p.found ? uint32_t(p.replay_start) : 0);
                put(p.found ? uint32_t(p.keep_len) : 0);
                put(p.found ? uint32_t(p.first_chunk) : 0);
            }
        }
        for (int n = 0; n < 6; ++n) {
            const int32_t hit = below(3) ? place(held, below(2) ? chunk : 128) : held;
            const int32_t prompt = hit + (below(2) ? 1 + below(1100) : place(7 * chunk, chunk));
            ops.push_back({4, uint32_t(prompt), uint32_t(hit), 0, 0});
            const auto gate = pr::checkpoint_gate(0, hit, prompt, chunk, known, th, true);
            const int32_t rows = prompt - hit, count = (rows + chunk - 1) / chunk;
            const uint8_t why = gate.verdict == pr::CkptGate::kContinuationClass ? 1
                : gate.allowed() && !gate.micro && gate.first_chunk != rows - (count - 1) * chunk && count > 2 ? 2 : 0;
            allowed += gate.allowed();
            small += gate.allowed() && gate.micro;
            large_two += why == 2;
            put(gate.allowed(), why);
            put(gate.allowed() ? uint32_t(gate.first_chunk) : 0, why);
            put(gate.allowed() && gate.force_prefill_class, why);
        }

        // Layer-20 checkpoints. One whose first chunk the C++ refuses would hide the ones before it, so chunks are
        // large enough here for both to agree: a prompt has at most two of them after its checkpoint.
        l20::Meta meta;
        for (int n = below(5); n > 0; --n) {
            const int32_t at = below(8) ? place(held, 128) / 128 * 128 : place(held, 64);
            const int32_t from = below(3) ? std::max(0, at - 2541 - below(500)) : below(at + 1);
            meta.push_back({at, from});
            ops.push_back({5, uint32_t(at), uint32_t(from), 0, 0});
        }
        for (int n = 0; n < 4; ++n) {
            const int32_t shared = below(3) ? held : place(held, 128);
            const int32_t prompt = shared + (below(2) ? below(3000) : below(2 * chunk));
            const l20::Plan p = l20::plan(meta, shared, prompt, chunk, known, th);
            bool plain = true;
            for (const auto& b : meta) plain = plain && prompt - b.c <= 2 * chunk;
            if (!plain || prompt == 0) continue;
            ops.push_back({6, uint32_t(prompt), uint32_t(shared), 0, 0});
            restarts += p.found;
            put(p.found);
            put(p.found ? uint32_t(p.boundary) : 0);
            put(p.found ? uint32_t(p.frontier_from) : 0);
            put(p.found ? uint32_t(p.gate.first_chunk) : 0);
            put(p.found && p.gate.force_prefill_class);
        }
        for (int n = 0; n < 2; ++n) {
            const int32_t prompt = place(6 * chunk, 128) + 1, at = below(prompt);
            ops.push_back({7, uint32_t(prompt), uint32_t(at), 0, 0});
            put_wide(pr::prefill_cost_rows(prompt));
            put_wide(l20::cost_rows(at, prompt));
            const int32_t step = below(2) ? 2048 : 128 * (1 + below(64));
            ops.push_back({8, uint32_t(prompt), uint32_t(step), 0, 0});
            const auto all = l20::prompt_boundaries(prompt, step);
            listed += long(all.size());
            put_wide(int64_t(all.size()));
            for (const int32_t c : all) put(uint32_t(c));
        }
    }

    const std::string stem = "resume_diff." + std::string(argv[2]);
    std::ofstream(stem + ".in", std::ios::binary)
        .write(reinterpret_cast<const char*>(ops.data()), std::streamsize(ops.size() * sizeof(Op)));
    const std::string command = std::string(argv[3]) + " < " + stem + ".in > " + stem + ".out";
    if (std::system(command.c_str()) != 0) {
        std::fprintf(stderr, "the program failed\n");
        return 1;
    }
    std::vector<uint32_t> got(want.size() + 1);
    std::ifstream file(stem + ".out", std::ios::binary);
    file.read(reinterpret_cast<char*>(got.data()), std::streamsize(got.size() * 4));
    if (size_t(file.gcount()) != want.size() * 4) {
        std::fprintf(stderr, "%ld bytes, and not %zu\n", long(file.gcount()), want.size() * 4);
        return 1;
    }
    long more = 0, neither = 0, other_first = 0;
    for (size_t at = 0; at < want.size(); ++at) {
        if (refused[at]) {
            // Three words. `resume` may allow more, and may choose another first chunk of three or more.
            const bool allows = got[at] == 1;
            if (refused[at] == 2 && !allows) {
                std::fprintf(stderr, "word %zu: refused, and the C++ allows it\n", at);
                return 1;
            }
            more += refused[at] == 1 && allows;
            neither += refused[at] == 1 && !allows;
            other_first += refused[at] == 2 && got[at + 1] != want[at + 1];
            at += 2;
        } else if (got[at] != want[at]) {
            std::fprintf(stderr, "word %zu: %u, and the C++ has %u\n", at, got[at], want[at]);
            return 1;
        }
    }
    std::printf("%zu questions agree. Plans: %ld near, %ld strict, %ld best. Checkpoints: %ld allowed, %ld of them with at "
                "most 1024 rows. Of three or more chunks, %ld that only `resume` allows, %ld that both refuse, and %ld of "
                "%ld with another first chunk. Layer 20: %ld restarts and %ld boundaries\n",
                ops.size(), plans[0], plans[1], plans[2], allowed, small, more, neither, other_first, large_two,
                restarts, listed);
    return 0;
}
