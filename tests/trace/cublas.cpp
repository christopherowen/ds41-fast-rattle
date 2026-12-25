// The part of cuBLAS that ds41-fast and the mover load by name for the image model, for tests/trace.
#include "recorder.hpp"

#include <cublas_v2.h>

#include <string>

using namespace trace;

namespace { struct Handle { cudaStream_t on = nullptr; }; }

extern "C" {

cublasStatus_t cublasCreate_v2(cublasHandle_t* out) {
    *out = reinterpret_cast<cublasHandle_t>(new Handle);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy_v2(cublasHandle_t h) {
    delete reinterpret_cast<Handle*>(h);
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t on) {
    reinterpret_cast<Handle*>(h)->on = on;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t of_a, cublasOperation_t of_b, int m, int n, int k,
                            const void* alpha, const void* a, cudaDataType a_type, int lda, const void* b,
                            cudaDataType b_type, int ldb, const void* beta, void* c, cudaDataType c_type, int ldc,
                            cublasComputeType_t compute, cublasGemmAlgo_t way) {
    if (fails("cublasGemmEx")) return CUBLAS_STATUS_EXECUTION_FAILED;
    const auto matrix = [](const void* at_, int type, int stride) {
        return at(at_) + " " + std::to_string(type) + "/" + std::to_string(stride);
    };
    step(stream(reinterpret_cast<Handle*>(h)->on),
         "product " + matrix(c, c_type, ldc) + " <- " + matrix(a, a_type, lda) + (of_a ? " t " : " n ")
             + matrix(b, b_type, ldb) + (of_b ? " t " : " n ") + std::to_string(m) + "x" + std::to_string(n) + "x"
             + std::to_string(k) + " by " + std::to_string(*static_cast<const float*>(alpha)) + " and "
             + std::to_string(*static_cast<const float*>(beta)) + " compute " + std::to_string(compute) + " way "
             + std::to_string(way));
    return CUBLAS_STATUS_SUCCESS;
}

}
