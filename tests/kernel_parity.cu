// Runs ds41-fast's own CUDA kernels on the inputs that kernels/ wrote, and compares their outputs with
// those of the Rust kernels, byte for byte. DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I$DS41 -I$DS41/include tests/kernel_parity.cu
//   ds41-oxide FOLDER && ./a.out FOLDER
#include "kernels/ds41_mxfp4_blackwell_mma.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

__global__ void tile_kernel(const uint32_t* a, const uint32_t* b, const uint32_t* sa, const uint32_t* sb, float* out) {
    const int lane = blockIdx.x * 32 + threadIdx.x;
    uint32_t b0, b1;
    ds41::cuda::dev_expand_8fp4_to_mxf8f6f4_b(b[lane], b0, b1);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    ds41::cuda::dev_mma_m16n8k32_e4m3_e2m1(d0, d1, d2, d3, a[lane * 4], a[lane * 4 + 1], a[lane * 4 + 2],
                                           a[lane * 4 + 3], b0, b1, sa[lane], sb[lane]);
    out[lane * 4] = d0;
    out[lane * 4 + 1] = d1;
    out[lane * 4 + 2] = d2;
    out[lane * 4 + 3] = d3;
}

namespace {
std::string folder;
int failures = 0;

std::vector<char> read(const char* name) {
    std::ifstream file(folder + "/" + name, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    if (bytes.empty()) {
        std::fprintf(stderr, "%s/%s is missing or empty\n", folder.c_str(), name);
        std::exit(2);
    }
    return bytes;
}

void must(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template <class T>
T* device(const std::vector<char>& bytes) {
    T* on_device = nullptr;
    must(cudaMalloc(&on_device, bytes.size()));
    must(cudaMemcpy(on_device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    return on_device;
}

void compare(const char* name, const void* on_device) {
    const auto rust = read(name);
    std::vector<char> cpp(rust.size());
    must(cudaMemcpy(cpp.data(), on_device, cpp.size(), cudaMemcpyDeviceToHost));
    size_t wrong = 0;
    for (size_t i = 0; i < cpp.size(); ++i) wrong += cpp[i] != rust[i];
    std::printf("[%s] %s: %zu bytes, %zu differ\n", wrong ? "FAIL" : "PASS", name, cpp.size(), wrong);
    failures += wrong != 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    folder = argv[1];

    const auto input = read("quant.input");
    constexpr int cols = 5120;
    const int rows = static_cast<int>(input.size() / sizeof(float) / cols);
    auto* fp8 = device<uint8_t>(std::vector<char>(input.size() / 4));
    auto* scales = device<uint8_t>(std::vector<char>(input.size() / 128));
    ds41::cuda::ds41_act_quant_mxfp8_kernel<<<(rows * (cols / 32) + 3) / 4, 128>>>(device<float>(input), fp8, scales,
                                                                                 rows, cols);
    must(cudaGetLastError());

    const auto a = read("tile.a");
    auto* out = device<float>(std::vector<char>(a.size()));
    tile_kernel<<<static_cast<int>(a.size() / 512), 32>>>(device<uint32_t>(a), device<uint32_t>(read("tile.b")),
                                                          device<uint32_t>(read("tile.scale_a")),
                                                          device<uint32_t>(read("tile.scale_b")), out);
    must(cudaGetLastError());
    must(cudaDeviceSynchronize());

    compare("quant.fp8", fp8);
    compare("quant.scales", scales);
    compare("tile.out", out);
    return failures != 0;
}
