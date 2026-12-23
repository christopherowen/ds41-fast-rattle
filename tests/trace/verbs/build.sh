#!/bin/bash
# In a container with g++: builds the stand-in and ds41-fast's ring against it. ORIG is the tree of ds41-fast.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; out=$2
flags="-std=c++17 -O2 -g -Wall -Wextra -I$here"
mkdir -p "$out"
g++ $flags -shared -fPIC -Wl,-soname,libibverbs.so.1 "$here/standin.cpp" -o "$out/libibverbs.so.1" -lpthread
python3 "$here/cut_mesh.py" "$orig" > "$out/mesh.inc"
g++ $flags -I"$out" -I"$orig/include" "$here/original.cpp" "$orig/src/gpu_direct_ring.cpp" \
    "$orig/src/rdma_direct4.cpp" -L"$out" \
    -l:libibverbs.so.1 -Wl,-rpath,"$out" -ldl -lpthread -o "$out/original"
g++ $flags -I"$orig/include" "$here/maps.cpp" -o "$out/maps"
