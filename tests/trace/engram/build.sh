#!/bin/bash
# build.sh ORIG OUT [STREAMS_PTX]: builds what run.py needs, except `engram_rank` and `engram_disk`.
# ORIG is ds41-fast. With kernels/streams/ds41_streams.ptx, build the GPU test instead of CUDA stand-ins.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; out=$2
mkdir -p "$out"
# `host_ue8m0_to_float` and `host_fp8_e4m3_to_float`, which are in a file that needs the whole engine.
sed -n '/^inline float host_ue8m0_to_float/,/^}/p; /^inline float host_fp8_e4m3_to_float/,/^}/p' \
    "$orig/src/engine/07_engram_store.cuh" > "$out/decode.inc"
cuda="-isystem /usr/local/cuda/include -I$out"
g++ -std=c++20 -O2 -Wall -I"$orig" -I"$orig/include" $cuda "$here/files.cpp" -o "$out/files"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/../verbs" -shared -fPIC -Wl,-soname,libibverbs.so.1 \
    "$here/../verbs/standin.cpp" -o "$out/libibverbs.so.1" -lpthread
g++ -std=c++20 -O2 -Wall -Wextra -U_FORTIFY_SOURCE -shared -fPIC "$here/../disk/standin.cpp" -o "$out/libdisk.so" -ldl
g++ -std=c++20 -O2 -Wall -Wextra -shared -fPIC "$here/../memory.cpp" -o "$out/libmemory.so" -ldl
if [ -n "$3" ]; then
    # Only the two device conversions and the kernel, not the provider and the rest of the engine.
    {
        echo '#include <cuda_bf16.h>'
        echo '#include "ds41_engram_hot_cache.hpp"'
        sed -n '/^__device__ .* dev_engram_ue8m0_to_float(/,/^}/p; /^__device__ .* dev_engram_fp8_e4m3_to_float(/,/^}/p;
            /^__global__ void rt_engram_dequant_264b_to_bf16_kernel(/,/^}/ {s/^__global__/extern "C" __global__/; p;}' \
            "$orig/src/engine/07_engram_store.cuh"
    } > "$out/decode.cu"
    nvcc -std=c++17 -O3 -arch=sm_121a -I"$orig/include" -cubin "$out/decode.cu" -o "$out/cpp.cubin"
    # This entry is self-contained. ptxas parses even unrelated instructions with -e.
    sed -n '/^\.version /p; /^\.target /p; /^\.address_size /p; /^\.visible \.entry decode_rows(/,/^}/p' "$3" > "$out/decode.ptx"
    ptxas -arch=sm_121a "$out/decode.ptx" -o "$out/rust.cubin"
    g++ -std=c++20 -O2 -Wall -Wextra $cuda "$here/gpu.cpp" -o "$out/gpu" -L/usr/local/cuda/lib64/stubs -lcuda
    exit 0
fi
g++ -std=c++20 -O2 -Wall -Wextra $cuda -shared -fPIC "$here/kernel.cpp" -o "$out/libkernel.so"
# The stand-in for CUDA, but all copies are done here, however big.
cuda="-std=c++17 -O2 -DREALLY_COPIED=(64u<<20) -isystem /usr/local/cuda/include -isystem /usr/local/cuda/include/cccl"
g++ $cuda -shared -fPIC -Wl,-soname,libcuda.so.1 "$here"/../{recorder,driver,runtime}.cpp -o "$out/libcuda.so.1" \
    -ldl -lpthread
g++ $cuda -shared -fPIC -Wl,-soname,libcublasLt.so.13 -I"$here/.." "$here/../cublaslt.cpp" \
    -o "$out/libcublasLt.so.13" -L"$out" -l:libcuda.so.1
