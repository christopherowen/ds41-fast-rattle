#!/bin/bash
# build.sh ORIG OUT: builds what run.py needs into the folder OUT, but for `engram_rank` and `engram_disk`. ORIG is the
# tree of ds41-fast.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; out=$2
mkdir -p "$out"
# `host_ue8m0_to_float` and `host_fp8_e4m3_to_float`, which are in a file that needs the whole engine.
sed -n '/^inline float host_ue8m0_to_float/,/^}/p; /^inline float host_fp8_e4m3_to_float/,/^}/p' \
    "$orig/src/engine/07_engram_store.cuh" > "$out/decode.inc"
cuda="-isystem /usr/local/cuda/include -I$out"
g++ -std=c++20 -O2 -Wall -I"$orig" -I"$orig/include" $cuda "$here/files.cpp" -o "$out/files"
g++ -std=c++20 -O2 -Wall -Wextra $cuda -shared -fPIC "$here/kernel.cpp" -o "$out/libkernel.so"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/../verbs" -shared -fPIC -Wl,-soname,libibverbs.so.1 \
    "$here/../verbs/standin.cpp" -o "$out/libibverbs.so.1" -lpthread
g++ -std=c++20 -O2 -Wall -Wextra -U_FORTIFY_SOURCE -shared -fPIC "$here/../disk/standin.cpp" -o "$out/libdisk.so" -ldl
g++ -std=c++20 -O2 -Wall -Wextra -shared -fPIC "$here/../memory.cpp" -o "$out/libmemory.so" -ldl
# The stand-in for CUDA, but all copies are done here, however big.
cuda="-std=c++17 -O2 -DREALLY_COPIED=(64u<<20) -isystem /usr/local/cuda/include -isystem /usr/local/cuda/include/cccl"
g++ $cuda -shared -fPIC -Wl,-soname,libcuda.so.1 "$here"/../{recorder,driver,runtime}.cpp -o "$out/libcuda.so.1" \
    -ldl -lpthread
g++ $cuda -shared -fPIC -Wl,-soname,libcublasLt.so.13 -I"$here/.." "$here/../cublaslt.cpp" \
    -o "$out/libcublasLt.so.13" -L"$out" -l:libcuda.so.1
