#!/bin/bash
# build.sh ORIG OUT [SPARKNET], in a container with g++: builds the stand-in and ds41-fast's ring against it. ORIG is
# the tree of ds41-fast. SPARKNET is the tree of dgx-spark-networking at v0.8.0. If it is there, then its library, what
# writes down the calls to it, and ds41-fast's ring of cables get built too.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; out=$2; sparknet=$3
flags="-std=c++17 -O2 -g -Wall -Wextra -I$here"
mkdir -p "$out"
g++ $flags -shared -fPIC -Wl,-soname,libibverbs.so.1 "$here/standin.cpp" -o "$out/libibverbs.so.1" -lpthread
python3 "$here/cut_mesh.py" "$orig" > "$out/mesh.inc"
ring="$here/original.cpp $orig/src/gpu_direct_ring.cpp $orig/src/rdma_direct4.cpp"
libraries="-L$out -l:libibverbs.so.1 -Wl,-rpath,$out -ldl -lpthread"
g++ $flags -I"$out" -I"$orig/include" $ring $libraries -o "$out/original"
g++ $flags -I"$orig/include" "$here/maps.cpp" -o "$out/maps"
[ -n "$sparknet" ] || exit 0
# As its own Makefile does it, but with the header of the stand-in.
for file in _roce_proxy _roce_config; do
    gcc -O2 -g -std=gnu11 -Wall -Wextra -fPIC -I"$sparknet/include" -I"$here" -c "$sparknet/sparknet/oneshot/$file.c" \
        -o "$out/$file.o"
done
gcc -shared "$out/_roce_proxy.o" "$out/_roce_config.o" -L"$out" -l:libibverbs.so.1 -lpthread -o "$out/sparknet_real.so"
g++ $flags -shared -fPIC -I"$sparknet/include" "$here/sparknet_log.cpp" -ldl -Wl,-soname,libsparknet_roce.so \
    -o "$out/libsparknet_roce.so"
# The transport asks for a header with all of the engine. Next to a copy of it lies a smaller one with that name.
mkdir -p "$out/transport"
cp "$orig/include/ds41_sparknet_transport.cuh" "$out/transport/"
for name in ds41_tp4_runtime.hpp cuda_bf16.h; do echo '#include "few_types.hpp"' > "$out/transport/$name"; done
g++ $flags -DDS41_HAS_SPARKNET=1 -I"$out/transport" -I"$out" -I"$sparknet/include" -I"$orig/include" $ring \
    -l:libsparknet_roce.so $libraries -o "$out/original_cables"
