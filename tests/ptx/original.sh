#!/bin/bash
# original.sh DS41 FOLDER: compiles the kernels of ds41-fast to PTX. DS41 is a checkout at the commit in upstreams.json.
set -e; mkdir -p "$2"; out=$(realpath "$2"); cd "$1"
flags="-std=c++17 -O3 --gpu-architecture sm_121a -I. -Iinclude -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 -ptx"
nvcc $flags src/ds41_engine.cu -o "$out/engine.ptx" &
nvcc $flags src/ds41_tp4_runtime.cu -o "$out/runtime.ptx" &
nvcc $flags vision/ds41_vision_kernels.cu -o "$out/vision.ptx" &
nvcc $flags kernels/ds41_glp.cu -o "$out/glp.ptx" &
nvcc $flags src/ds41_page_kinds.cu -o "$out/kinds.ptx" &
# The engine has these only if it's built with SparkNet.
nvcc $flags -x cu include/ds41_ring4_paired_rs.hpp -o "$out/cables.ptx" &
for job in $(jobs -p); do wait "$job"; done
