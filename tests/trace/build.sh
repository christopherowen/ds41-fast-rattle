#!/bin/bash
# In the container: build.sh ORIG OBJ OUT builds the stand-ins and the traced original. ORIG is the tree of
# ds41-fast. OBJ keeps `runtime.o`, which takes five minutes and is made once. OUT gets the libraries and the
# program. With ONLY_STAND_INS=1 it makes just the libraries, which is all that the mover needs. With MORE=--coverage
# and folders of its own, the program notes which lines of ds41-fast run, for `lines.py`.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; obj=$(realpath -m "$2"); out=$(realpath -m "$3"); root=/usr/local/cuda
inc="-I$root/include -I$root/include/cccl"
flags="-std=c++17 -O1 -g -Wall -Wextra -Wno-unused-parameter -fPIC $inc"
mkdir -p "$out"
g++ $flags -shared -Wl,-soname,libcuda.so.1 "$here"/{recorder,driver,runtime}.cpp -o "$out/libcuda.so.1" -ldl -lpthread
g++ $flags -shared -Wl,-soname,libcublasLt.so.13 -I"$here" "$here/cublaslt.cpp" -o "$out/libcublasLt.so.13" -L"$out" \
    -l:libcuda.so.1
[ -n "$ONLY_STAND_INS" ] && exit
mkdir -p "$obj"
[ -f "$obj/runtime.o" ] || (cd "$orig" && "$here/host_only.sh" src/ds41_tp4_runtime.cu "$obj/runtime.o")
python3 "$here/names.py" "$orig/include/ds41_tp4_runtime.hpp" > "$out/names.inc"
defs="-DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1"
cd "$orig"
for f in src/pack_vmm_loader.cpp src/ds41_glp.cpp; do g++ -std=c++17 -O1 -g $defs $inc -I. -Iinclude -c $f -o \
    "$out/$(basename $f .cpp).o"; done
INC="-I$out -I$here" "$here/host_only.sh" "$here/original.cu" "$out/original.o"
g++ $MORE -rdynamic "$out"/{original,pack_vmm_loader,ds41_glp}.o "$obj/runtime.o" -L"$out" -l:libcuda.so.1 \
    -Wl,-rpath,"$out" -ldl -lpthread -o "$out/original"
