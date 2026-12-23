// Compares the module `prefix_image` of `gallery` with include/ds41_prefix_image.hpp on random prompts with images.
//
//   bazel build //tests/gallery_run
//   g++ -std=c++20 -O2 -I<ds41-fast>/include tests/prefix_diff.cpp -o prefix_diff
//   ./prefix_diff 200000 1 bazel-bin/tests/gallery_run/gallery_run
//
// One difference is meant, the same as in tests/resume_diff.cpp: the second way to cut the rows after a checkpoint is
// half of a whole chunk and the rest, and the C++ has all rows in equal parts. So `go_on` is compared with the C++'s
// own checks of each way, and the answers that differ from the C++'s are counted.
#include "ds41_prefix_image.hpp"

#include <cstdio>
#include <fstream>
#include <random>
#include <string>

namespace pi = ds41::prefix_image;
namespace pr = ds41::prefix_resume;

std::mt19937_64 rng;
int32_t below(int64_t n) { return static_cast<int32_t>(rng() % static_cast<uint64_t>(n)); }

std::vector<uint32_t> input;
void ask(std::initializer_list<uint32_t> words) { input.insert(input.end(), words); }

// Images in the order of the prompt, some of them side by side, and rarely one with no rows.
pi::Marks make(int32_t length) {
    pi::Marks marks;
    const int32_t gap = below(3) ? 1 + below(length) : 1 + below(300);
    for (int32_t at = below(gap); at < length && marks.size() < 40; at += below(4) ? below(gap) : 0) {
        pi::ImageMark mark;
        mark.start = at;
        mark.len = below(50) ? 1 + below(below(4) ? 1200 : 9000) : 0;
        mark.n_vit_h = 1 + below(3);
        mark.n_vit_w = 1 + below(3);
        mark.id[0] = static_cast<uint8_t>(below(4));
        mark.id[31] = 1;
        marks.push_back(mark);
        at = mark.end();
    }
    return marks;
}

// Another prompt with much in common.
pi::Marks change(pi::Marks marks, int32_t length) {
    if (marks.empty() || below(8) == 0) return make(length);
    const size_t at = below(marks.size());
    switch (below(9)) {
        case 0: marks[at].id[0] ^= 1; break;
        case 1: marks[at].n_vit_h ^= 1; break;
        case 2: marks[at].n_vit_w ^= 1; break;
        case 3: marks[at].len += 1; break;
        case 4: marks[at].start += marks[at].len > 0; break;
        case 5: marks.erase(marks.begin() + at); break;
        case 6: marks.resize(at); break;
        case 7: {
            const pi::Marks more = make(length);
            for (const pi::ImageMark& mark : more) {
                if (mark.start >= marks.back().end()) marks.push_back(mark);
            }
            break;
        }
        default: break;
    }
    for (size_t n = 1; n < marks.size(); ++n) marks[n].start = std::max(marks[n].start, marks[n - 1].end());
    return marks;
}

void ask(const pi::Marks& marks) {
    ask({uint32_t(marks.size())});
    for (const pi::ImageMark& mark : marks) {
        ask({uint32_t(mark.start), uint32_t(mark.len), mark.n_vit_h, mark.n_vit_w, mark.id[0]});
    }
}

// A row at or near the end of an image or of a chunk, or anywhere.
int32_t row(const pi::Marks& marks, int32_t chunk, int32_t length) {
    int32_t at = below(length + 1);
    const int kind = below(4);
    if (kind == 0 && !marks.empty()) {
        const pi::ImageMark& mark = marks[below(marks.size())];
        at = below(2) ? mark.start : mark.end();
    }
    if (kind == 1) at = at / chunk * chunk;
    if (kind <= 1) at += below(3) - 1;
    return std::min(std::max(at, 0), length);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "prefix_diff ROUNDS SEED PROGRAM\n");
        return 2;
    }
    const long rounds = std::atol(argv[1]);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    std::vector<uint32_t> want;
    long limits[3] = {}, with = 0, chunks_asked = 0, gates = 0, cuts[4] = {}, more = 0, fewer = 0, other = 0;
    for (long round = 0; round < rounds; ++round) {
        static const int32_t sizes[] = {2688, 4096, 8192, 8192, 16384, 3072, 1024, 2560, 8000};
        const int32_t chunk = sizes[below(9)], length = 1 + below(6 * chunk);
        const pi::Marks donor = make(length), prompt = change(donor, length);

        for (int n = 0; n < 4; ++n) {
            const int32_t common = row(below(2) ? donor : prompt, chunk, length);
            const bool matters = below(4) != 0;
            const int32_t step = below(40) ? chunk : 0;
            const pi::ReuseCap cap = pi::reuse_cap(donor, prompt, common, step, matters);
            ask({6});
            ask(donor);
            ask(prompt);
            ask({uint32_t(common), uint32_t(step), matters});
            want.push_back(cap.cap);
            want.push_back(uint32_t(cap.reason));
            ++limits[int(cap.reason)];
        }
        for (int n = 0; n < 4; ++n) {
            const int32_t a = row(prompt, chunk, length), b = below(2) ? row(prompt, chunk, length) : a + below(2100);
            const bool reused = below(3) != 0;
            const bool is = pi::chunk_vision_class(prompt, std::min(a, b), std::max(a, b), chunk, reused);
            ask({7});
            ask(prompt);
            ask({uint32_t(chunk), uint32_t(std::min(a, b)), uint32_t(std::max(a, b)), reused});
            want.push_back(is);
            with += is;
            ++chunks_asked;
        }
        if (prompt.empty()) continue;
        pr::DispatchThresholds th;
        th.sp_min_m = below(3) ? 640 : 256 + below(4000);
        th.pp_min_m = below(3) ? 1025 : 1025 + below(4000);
        th.kernel_min_m = below(3) ? 1025 : 1025 + below(6000);
        const uint32_t kernels = pr::dispatch_class(chunk, th);
        for (int n = 0; n < 6; ++n) {
            const int32_t hit = row(prompt, below(2) ? chunk : 128, length);
            const int32_t rows = below(2) ? 1 + below(2 * chunk) : std::max(1, row(prompt, chunk, 5 * chunk));
            const int32_t all = hit + rows;
            pr::Provenance known;
            known.relaxed_end = below(8) ? hit : hit - 1 + below(3);
            if (hit == 0) continue;
            ask({8, uint32_t(chunk), uint32_t(th.sp_min_m), uint32_t(th.pp_min_m), uint32_t(th.kernel_min_m)});
            ask(prompt);
            ask({uint32_t(all), uint32_t(hit), uint32_t(known.relaxed_end)});
            const pr::CkptGateResult gate = pi::checkpoint_gate(0, hit, all, chunk, known, th, prompt, below(2));
            const int32_t theirs = gate.allowed() ? gate.first_chunk : 0;
            int32_t first = theirs;
            if (gate.allowed() || gate.verdict == pr::CkptGate::kContinuationClass) {
                const int32_t rest = (rows - 1) % chunk + 1, both = chunk + rest;
                const int32_t half = rows < chunk ? rest : (both + 1) / 2;
                const int32_t ways[3] = {rest, half, std::min(rows, chunk - hit % chunk)};
                first = 0;
                int way = 0;
                for (; way < 3; ++way) {
                    if (pr::continuation_chunks_in_class(rows, ways[way], chunk, kernels, th) &&
                        pi::continuation_uniform(prompt, hit, all, ways[way], chunk)) {
                        first = ways[way];
                        break;
                    }
                }
                ++cuts[way];
            }
            more += first != 0 && theirs == 0;
            fewer += first == 0 && theirs != 0;
            other += first != 0 && theirs != 0 && first != theirs;
            want.push_back(uint32_t(first));
            ++gates;
        }
    }

    const std::string stem = "prefix_diff." + std::string(argv[2]);
    std::ofstream(stem + ".in", std::ios::binary)
        .write(reinterpret_cast<const char*>(input.data()), std::streamsize(input.size() * 4));
    if (std::system((std::string(argv[3]) + " < " + stem + ".in > " + stem + ".out").c_str()) != 0) {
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
    for (size_t at = 0; at < want.size(); ++at) {
        if (got[at] != want[at]) {
            std::fprintf(stderr, "word %zu: %u, and the C++ has %u\n", at, got[at], want[at]);
            return 1;
        }
    }
    std::printf("All answers agree. Limits: %ld at the end of what is common, %ld at an image, %ld at a chunk of "
                "another kind. Chunks: %ld, and %ld run as ones with images. Checkpoints: %ld, of them %ld go on with "
                "the rest first, %ld with a half, %ld up to the end of a chunk, and %ld don't, though the slot's rows "
                "could be used. Against the C++, %ld more go on, %ld fewer, and %ld with another first chunk\n",
                limits[0], limits[1], limits[2], chunks_asked, with, gates, cuts[0], cuts[1], cuts[2], cuts[3], more,
                fewer, other);
    return 0;
}
