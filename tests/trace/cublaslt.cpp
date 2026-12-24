// The part of cuBLASLt that ds41-fast and the mover load by name, for tests/trace.
#include "recorder.hpp"

#include <cublasLt.h>

#include <cstdio>
#include <cstring>
#include <map>

using namespace trace;

namespace {
struct Layout { int type; uint64_t rows, columns; int64_t stride; };
struct Work { int compute, scale_type; std::map<int, std::string> set; std::map<int, const void*> pointers; };
const char* letters(int transposed) { return transposed ? "t" : "n"; }
std::string shape(const void* l) {
    const auto* it = static_cast<const Layout*>(l);
    return std::to_string(it->rows) + "x" + std::to_string(it->columns) + "/" + std::to_string(it->stride) + ":"
        + std::to_string(it->type);
}
}  // namespace

extern "C" {

size_t cublasLtGetVersion() { return 130110; }   // 13.11, one of the two that ds41-fast has measured
cublasStatus_t cublasLtCreate(cublasLtHandle_t* out) {
    *out = reinterpret_cast<cublasLtHandle_t>(new int);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) { delete reinterpret_cast<int*>(h); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* out, cublasComputeType_t compute, cudaDataType_t scale) {
    *out = reinterpret_cast<cublasLtMatmulDesc_t>(new Work{compute, scale, {}, {}});
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) {
    delete reinterpret_cast<Work*>(d);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t what,
                                              const void* value, size_t size) {
    auto* work = reinterpret_cast<Work*>(d);
    // As the library does: it takes only the size that the attribute has. These two are pointers, the others that are
    // used here are `int32_t`.
    const bool pointer = what == CUBLASLT_MATMUL_DESC_A_SCALE_POINTER || what == CUBLASLT_MATMUL_DESC_B_SCALE_POINTER;
    if (size != (pointer ? 8 : 4)) return CUBLAS_STATUS_INVALID_VALUE;
    if (pointer) { std::memcpy(&work->pointers[what], value, 8); return CUBLAS_STATUS_SUCCESS; }
    int64_t number = 0;
    std::memcpy(&number, value, size);
    work->set[what] = std::to_string(number);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* out, cudaDataType_t type, uint64_t rows,
                                          uint64_t columns, int64_t stride) {
    *out = reinterpret_cast<cublasLtMatrixLayout_t>(new Layout{type, rows, columns, stride});
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) {
    delete reinterpret_cast<Layout*>(l);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* out) {
    *out = reinterpret_cast<cublasLtMatmulPreference_t>(new int);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) {
    delete reinterpret_cast<int*>(p);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t what,
                                                    const void*, size_t size) {
    // Nothing else is set here, and it is a `uint64_t`.
    return what == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES && size == 8 ? CUBLAS_STATUS_SUCCESS
                                                                        : CUBLAS_STATUS_INVALID_VALUE;
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                              cublasLtMatrixLayout_t,
                                              cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                  cublasLtMatmulPreference_t, int asked,
                                              cublasLtMatmulHeuristicResult_t* out, int* found) {
    std::memset(out, 0, sizeof *out * asked);
    out[0].state = CUBLAS_STATUS_SUCCESS;
    *found = 1;
    return CUBLAS_STATUS_SUCCESS;
}
// ds41-fast only takes a way that doesn't split K. With any other it uses its own kernels, and says nothing.
cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t*,
                                                    cublasLtMatmulAlgoConfigAttributes_t what,
                                                    void* value, size_t size, size_t* written) {
    // As the library does: these two are `uint16_t`, the others have four bytes, and it takes no other size.
    const bool small = what == CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID || what == CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID;
    if (size != (small ? 2 : 4)) return CUBLAS_STATUS_INVALID_VALUE;
    std::memset(value, 0, size);
    if (what == CUBLASLT_ALGO_CONFIG_SPLITK_NUM) {
        const uint32_t one = 1;
        std::memcpy(value, &one, 4);
    }
    if (written) *written = size;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t d, const void*, const void* a,
                              cublasLtMatrixLayout_t la, const void* b,
                              cublasLtMatrixLayout_t lb, const void*, const void* c, cublasLtMatrixLayout_t, void* out,
                                  cublasLtMatrixLayout_t ld,
                              const cublasLtMatmulAlgo_t*, void* workspace, size_t bytes, cudaStream_t on) {
    if (fails("cublasLtMatmul")) return CUBLAS_STATUS_EXECUTION_FAILED;
    const auto* work = reinterpret_cast<const Work*>(d);
    std::string line = "multiply " + at(out) + " " + shape(ld) + " <- " + at(a) + " " + shape(la) + " " + at(b) + " "
        + shape(lb) +
                       " compute " + std::to_string(work->compute);
    for (const auto& [what, number] : work->set) line += " " + std::to_string(what) + "=" + number;
    for (const auto& [what, pointer] : work->pointers) line += " " + std::to_string(what) + "=" + at(pointer);
    if (c != out && c) line += " plus " + at(c);
    step(stream(on), line + " workspace " + at(workspace) + " " + std::to_string(bytes));
    return CUBLAS_STATUS_SUCCESS;
}

}
