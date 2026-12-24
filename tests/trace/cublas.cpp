// The part of cuBLAS that ds41-fast and the mover load by name for the image model, for tests/trace.
#include "recorder.hpp"

#include <cublas_v2.h>

#include <cstring>

using namespace trace;

namespace {
struct Handle { cudaStream_t stream = nullptr; };
}

extern "C" {

cublasStatus_t cublasCreate_v2(cublasHandle_t* out) {
    *out = reinterpret_cast<cublasHandle_t>(new Handle);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy_v2(cublasHandle_t h) { delete reinterpret_cast<Handle*>(h); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t stream) {
    reinterpret_cast<Handle*>(h)->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                            const void* alpha, const void* a, cudaDataType_t type_a, int lda, const void* b,
                            cudaDataType_t type_b, int ldb, const void* beta, void* c, cudaDataType_t type_c, int ldc,
                            cublasComputeType_t compute, cublasGemmAlgo_t algorithm) {
    if (fails("cublasGemmEx")) return CUBLAS_STATUS_EXECUTION_FAILED;
    float factors[2];
    std::memcpy(&factors[0], alpha, 4);
    std::memcpy(&factors[1], beta, 4);
    const auto part = [](const void* address, int type, int stride) {
        return at(address) + "/" + std::to_string(stride) + ":" + std::to_string(type);
    };
    step(stream(reinterpret_cast<Handle*>(h)->stream), "gemm " + std::to_string(m) + "x" + std::to_string(n) + "x"
        + std::to_string(k) + " " + part(c, type_c, ldc) + " <- " + part(a, type_a, lda) + " " + part(b, type_b, ldb)
        + " transposed " + std::to_string(ta) + std::to_string(tb) + " factors " + std::to_string(factors[0]) + " "
        + std::to_string(factors[1]) + " compute " + std::to_string(compute) + " with " + std::to_string(algorithm));
    return CUBLAS_STATUS_SUCCESS;
}

}
