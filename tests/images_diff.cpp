// Compares `images` with the C++ and C that it replaces, by way of the program `images_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json.
//   gcc -std=c11 -O2 -w -c $DS41/front/img/decode.c -o decode.o
//   g++ -std=c++20 -O2 -I$DS41/include tests/images_diff.cpp decode.o -o images_diff
//   ./images_diff COUNT SEED WIDTHS ./images_run
//
// COUNT is how many random questions of each kind there are. WIDTHS is how many widths are tried with each height that
// an image can have, spread over all widths. 16384 tries every size.
//
// `plan_image_grid_1214` of the C++ is the same as that of vision.rs. The magic bytes and the limits are only in Rust,
// so `measured` repeats them. `rows` repeats what 14_c_api.cuh and 12_step_tp4.cuh do with `vis_positions`.
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int ds41_img_info(const unsigned char* data, int len, int* w, int* h, size_t budget);

namespace {
using namespace ds41::vision;
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
uint64_t within(uint64_t low, uint64_t high) { return low + below(high - low + 1); }

constexpr uint32_t longest = 16384, most_pixels = 32000000;

size_t plans = 0, no_plans = 0, sizes = 0, no_sizes[6] = {}, prompts = 0, wrong_prompts = 0, parts = 0;

void planned(uint32_t width, uint32_t height, uint32_t out[6]) {
    std::fill(out, out + 6, 0);
    ImageGridPlan plan;
    if (width == 0 || height == 0) { out[0] = 1; return; }
    if (width > longest || height > longest) { out[0] = 2; return; }
    if (!plan_image_grid_1214(width, height, plan)) { out[0] = 3; return; }
    if (plan.best_width != 14 * plan.n_vit_w || plan.best_height != 14 * plan.n_vit_h) std::abort();
    const uint32_t found[] = {0, plan.n_vit_h, plan.n_vit_w, plan.n_llm_h, plan.n_llm_w, plan.span_tokens};
    std::copy(found, found + 6, out);
}

// Any size, with those more often where the plan changes its way.
void plan(Words& in, Words& out) {
    uint32_t width = below(4) ? below(longest + 1) : 1u << below(15);
    uint32_t height = below(4) ? below(longest + 1) : 1u << below(15);
    switch (below(6)) {
        case 0: width = below(100); break;
        case 1: height = below(100); break;
        case 2: height = width ? std::min<uint32_t>(295936 / width + below(3), 20000) : 0; break;
        case 3: width = below(8) ? width : uint32_t(rng()); height = below(8) ? height : uint32_t(rng()); break;
    }
    if (below(2)) std::swap(width, height);
    in.insert(in.end(), {0, width, height});
    uint32_t words[6];
    planned(width, height, words);
    ++(words[0] ? no_plans : plans);
    out.insert(out.end(), words, words + 6);
}

// Every image of this width that the server takes.
void plan_all(uint32_t width, Words& in, Words& out) {
    const uint32_t high = std::min(longest, most_pixels / width) + 1;
    in.insert(in.end(), {1, width, 1, high});
    uint32_t mixed = 2166136261u, words[6];
    for (uint32_t height = 1; height < high; ++height) {
        planned(width, height, words);
        if (words[0]) std::abort();
        for (uint32_t word : words) mixed = (mixed ^ word) * 16777619u;
    }
    plans += high - 1;
    out.push_back(mixed);
}

using Bytes = std::vector<unsigned char>;
void two(Bytes& file, uint32_t value) { file.push_back(value >> 8 & 255); file.push_back(value & 255); }
void four(Bytes& file, uint32_t value) { two(file, value >> 16); two(file, value & 65535); }
void name(Bytes& file, const char* text) { file.insert(file.end(), text, text + 4); }

// Whether a side of the last file is too long. Of the longest ones the original says that the header is wrong.
bool is_long = false;
uint32_t side() {
    const uint32_t kind = below(5);
    const uint32_t side = kind == 0 ? within(16380, 16390) : kind == 1 ? 1u << below(18) : within(1, 7000);
    is_long = is_long || side > longest;
    return side;
}

Bytes png() {
    static const unsigned char magic[] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10}, depths[] = {1, 2, 4, 8, 16};
    static const unsigned char colors[] = {0, 2, 3, 4, 6};
    Bytes file(magic, magic + 8);
    if (below(5) == 0) {
        const uint32_t count = below(8);
        four(file, count); name(file, "CgBI");
        for (uint32_t i = 0; i < count + 4; ++i) file.push_back(rng());
    }
    four(file, 13); name(file, "IHDR"); four(file, side()); four(file, side());
    file.push_back(depths[below(5)]); file.push_back(colors[below(5)]);
    file.push_back(0); file.push_back(0); file.push_back(below(2));
    for (int i = 0; i < 4; ++i) file.push_back(rng());
    // `stbi_info` reads on up to the pixels, and wants a palette before them.
    if (file[file.size() - 8] == 3) {
        four(file, 3); name(file, "PLTE");
        for (int i = 0; i < 7; ++i) file.push_back(rng());
    }
    four(file, 4); name(file, "IDAT"); four(file, 0); four(file, 0);
    four(file, 0); name(file, "IEND"); four(file, 0);
    return file;
}

Bytes jpeg() {
    Bytes file = {0xff, 0xd8};
    for (uint64_t left = below(6); left > 0; --left) {
        for (uint64_t fill = below(4) ? 0 : below(4); fill > 0; --fill) file.push_back(0xff);
        file.push_back(0xff);
        switch (below(5)) {
            case 0:
                file.push_back(0xdb); two(file, 67); file.push_back(below(4));
                for (int i = 0; i < 64; ++i) file.push_back(within(1, 255));
                break;
            case 1:
                file.push_back(0xc4); two(file, 2 + 17 + 3); file.push_back(below(2) * 16 + below(4));
                for (int i = 0; i < 16; ++i) file.push_back(i == 2 ? 3 : 0);
                for (int i = 0; i < 3; ++i) file.push_back(i);
                break;
            case 2: file.push_back(0xdd); two(file, 4); two(file, below(70)); break;
            default: {
                const uint32_t count = below(8) ? below(40) : below(4000);
                file.push_back(below(4) ? 0xe0 + below(16) : 0xfe); two(file, count + 2);
                for (uint32_t i = 0; i < count; ++i) file.push_back(rng());
            }
        }
    }
    const uint32_t planes = below(2) ? 3 : 1;
    file.push_back(0xff); file.push_back(0xc0 + below(3)); two(file, 8 + 3 * planes); file.push_back(8);
    two(file, std::min(side(), 65535u)); two(file, std::min(side(), 65535u)); file.push_back(planes);
    for (uint32_t i = 0; i < planes; ++i) { file.push_back(i + 1); file.push_back(i ? 0x11 : 0x22); file.push_back(0); }
    return file;
}

// What the server says of the size. 0 and the size, or the reason.
void measured(const Bytes& file, uint32_t out[3]) {
    static const unsigned char png_magic[] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10}, jpeg_magic[] = {0xff, 0xd8, 0xff};
    out[1] = out[2] = 0;
    const bool is_png = file.size() >= 8 && std::memcmp(file.data(), png_magic, 8) == 0;
    const bool is_jpeg = file.size() >= 3 && std::memcmp(file.data(), jpeg_magic, 3) == 0;
    int width = 0, height = 0;
    if (file.empty()) { out[0] = 1; return; }
    if (file.size() > 18874368) { out[0] = 2; return; }
    if (!is_png && !is_jpeg) { out[0] = 3; return; }
    if (!ds41_img_info(file.data(), int(file.size()), &width, &height, 2u << 20)) { out[0] = 4; return; }
    const bool too_long = uint32_t(width) > longest || uint32_t(height) > longest;
    if (too_long || uint64_t(width) * height > most_pixels) { out[0] = 5; return; }
    out[0] = 0; out[1] = width; out[2] = height;
}

// Rattle's answer is checked in `main`: it may know a size where the original already sees that the file is damaged.
struct File { size_t at; uint32_t want[3]; bool whole, is_long; };
std::vector<File> files;
Bytes made(bool& whole) {
    is_long = false;
    Bytes file = below(2) ? png() : jpeg();
    whole = below(2) == 0;
    if (!whole) switch (below(5)) {
        case 0: file.resize(below(file.size() + 1)); break;
        case 1: file.erase(file.begin() + below(file.size())); break;
        case 2: file.insert(file.begin() + below(file.size()), rng()); break;
        case 3: for (uint64_t left = within(1, 3); left > 0; --left) file[below(file.size())] ^= 1 << below(8); break;
        default: file[below(std::min<size_t>(file.size(), 40))] = below(2) ? rng() : 255; break;
    }
    return file;
}

void add(Words& in, const Bytes& file) {
    in.push_back(2); in.push_back(file.size());
    for (size_t at = 0; at < file.size(); at += 4) {
        uint32_t word = 0;
        std::memcpy(&word, file.data() + at, std::min<size_t>(4, file.size() - at));
        in.push_back(word);
    }
}

void rows(Words& in, Words& out) {
    std::vector<int32_t> prompt;
    std::vector<ImageSpanMeta> images;
    // Now and then there are about as many rows of images as a prompt may have.
    const bool full = below(60) == 0;
    const uint64_t count = full ? within(14, 21) : below(6) ? below(5) : below(40);
    const auto text = [&](uint64_t most) {
        for (uint64_t left = below(most); left > 0; --left) prompt.push_back(below(129264));
    };
    for (uint64_t i = 0; i < count; ++i) {
        text(below(3) ? 40 : 2);
        ImageSpanMeta image;
        const bool large = below(4) == 0;
        do {
            image.n_vit_h = full ? within(82, 96) : within(1, large ? 3 * 32 : 12);
            image.n_vit_w = full ? within(82, 96) : within(1, large ? 3 * 32 : 12);
            image.n_llm_h = ceil_div_u32(image.n_vit_h, 3); image.n_llm_w = ceil_div_u32(image.n_vit_w, 3);
            image.span_len = num_image_tokens(image.n_llm_h, image.n_llm_w);
        } while (image.span_len > 1024);
        image.span_start = prompt.size();
        prompt.insert(prompt.end(), image.span_len, kVisionPlaceholderId);
        images.push_back(image);
    }
    text(60);
    if (below(3) == 0 && !images.empty()) {
        ImageSpanMeta& image = images[below(images.size())];
        switch (below(5)) {
            case 0: image.span_start += within(1, 3); break;
            case 1: image.span_start -= std::min<uint32_t>(image.span_start, within(1, 3)); break;
            case 2: std::swap(image, images[below(images.size())]); break;
            case 3: prompt[image.span_start + below(image.span_len)] = below(200000); break;
            case 4: prompt.resize(below(prompt.size())); break;
        }
    }
    const uint32_t kept = below(3) ? below(prompt.size() + 1) : 0, step = below(4) ? within(1, 700) : 4096;
    in.insert(in.end(), {3, uint32_t(prompt.size())});
    in.insert(in.end(), prompt.begin(), prompt.end());
    in.push_back(images.size());
    for (const ImageSpanMeta& image : images) in.insert(in.end(), {image.span_start, image.span_len});
    in.insert(in.end(), {kept, step});
    ++prompts;
    if (!validate_vl_image_spans(prompt.data(), prompt.size(), images.data(), images.size())) {
        ++wrong_prompts;
        out.push_back(0);
        return;
    }
    out.push_back(1);
    Words positions;
    for (const ImageSpanMeta& image : images) {
        const bool needed = image.span_start + image.span_len > kept;
        out.push_back(needed);
        for (uint32_t k = 0; needed && k < image.span_len; ++k) positions.push_back(image.span_start + k);
    }
    for (uint32_t low = kept; low < prompt.size();) {
        const uint32_t high = std::min<uint64_t>(uint64_t(low) + step, prompt.size());
        const auto first = std::lower_bound(positions.begin(), positions.end(), low);
        const auto last = std::lower_bound(first, positions.end(), high);
        out.push_back(first - positions.begin()); out.push_back(last - first);
        ++parts;
        low = high;
    }
}

Words answers(const Words& in, const std::string& program) {
    const std::string asked = "images_diff.in", said = "images_diff.out";
    FILE* file = std::fopen(asked.c_str(), "wb");
    std::fwrite(in.data(), 4, in.size(), file);
    std::fclose(file);
    if (std::system((program + " < " + asked + " > " + said).c_str()) != 0) {
        std::puts("the program failed");
        std::exit(1);
    }
    Words out;
    file = std::fopen(said.c_str(), "rb");
    uint32_t word;
    while (std::fread(&word, 4, 1, file) == 1) out.push_back(word);
    std::fclose(file);
    return out;
}

void same(const Words& in, const Words& want, const std::string& program, const char* what) {
    const Words got = answers(in, program);
    const size_t at = std::mismatch(want.begin(), want.end(), got.begin(), got.end()).first - want.begin();
    if (got == want) return;
    std::printf("%s differ at word %zu of %zu, got %zu\n", what, at, want.size(), got.size());
    std::exit(1);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const uint64_t count = std::strtoull(argv[1], nullptr, 10), widths = std::strtoull(argv[3], nullptr, 10);
    const std::string program = argv[4];
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in, want;
    for (uint64_t i = 0; i < count; ++i) plan(in, want);
    same(in, want, program, "plans");
    in.clear(); want.clear();
    for (uint64_t i = 0; i < widths; ++i) plan_all(1 + (i * longest + below(longest)) / widths % longest, in, want);
    same(in, want, program, "plans of all heights");
    std::printf("plans: %zu, and %zu sizes without one\n", plans, no_plans);

    in.clear(); want.clear();
    for (uint64_t i = 0; i < count / 10; ++i) rows(in, want);
    same(in, want, program, "rows");
    std::printf("prompts: %zu, of them %zu wrong; %zu parts\n", prompts, wrong_prompts, parts);

    in.clear();
    for (uint64_t i = 0; i < count; ++i) {
        File file;
        const Bytes bytes = made(file.whole);
        file.at = in.size();
        measured(bytes, file.want);
        file.is_long = is_long;
        add(in, bytes);
        files.push_back(file);
    }
    const Words got = answers(in, program);
    size_t at = 0, later = 0;
    for (const File& file : files) {
        const uint32_t reason = at < got.size() ? got[at++] : 99;
        uint32_t size[2] = {};
        if (reason == 0 && at + 2 <= got.size()) { size[0] = got[at]; size[1] = got[at + 1]; at += 2; }
        const bool is_same = reason == file.want[0] && size[0] == file.want[1] && size[1] == file.want[2];
        // A side is too long, or the file is damaged after its size and `pictures` refuses it.
        const bool is_later = file.want[0] == 4 && (reason == 5 && file.is_long || !file.whole && reason % 5 == 0);
        if (!is_same && !is_later) {
            std::printf("size at word %zu: want %u %u %u, got %u %u %u\n", file.at, file.want[0], file.want[1],
                        file.want[2], reason, size[0], size[1]);
            return 1;
        }
        later += is_later;
        ++(file.want[0] ? no_sizes[file.want[0]] : sizes);
    }
    if (at != got.size()) { std::puts("too many answers"); return 1; }
    std::printf("files: %zu with a size; %zu empty, %zu unknown, %zu wrong (%zu get a size) and %zu too large\n",
                sizes, no_sizes[1], no_sizes[3], no_sizes[4], later, no_sizes[5]);
}
