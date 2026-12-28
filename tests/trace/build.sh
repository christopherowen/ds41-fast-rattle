#!/bin/bash
# In the container: build.sh ORIG OBJ OUT builds the stand-ins and the traced original. ORIG is the tree of
# ds41-fast. OBJ keeps `runtime.o`, which takes five minutes and is made once. OUT gets the libraries and the
# program. With ONLY_STAND_INS=1 it makes just the libraries, which is all that the mover needs. With LIVE=1 kernels can
# really run in them, see `live.cpp`. With RING=1 the original has its own ring, see `mesh.cu`, and OBJ keeps `mesh.o`
# too. With SPARKNET as well, the tree of dgx-spark-networking at v0.8.0, that is a ring of cables, and OBJ has to be
# another folder than for a switch. With MORE=--coverage and folders of its own, the program notes which lines of
# ds41-fast run, for `lines.py`.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; obj=$(realpath -m "$2"); out=$(realpath -m "$3"); root=/usr/local/cuda
inc="-I$root/include -I$root/include/cccl"
flags="-std=c++17 -O1 -g -Wall -Wextra -Wno-unused-parameter -fPIC $inc"
mkdir -p "$out"
if [ -n "$LIVE" ]; then
    live="$here/live.cpp $here/sends.cpp $here/sums.cpp $out/interpret.o"
    g++ -std=c++20 -O2 -march=native -frounding-math -ffp-contract=off -fPIC -c "$here/../ptx/interpret.cpp" -o "$out/interpret.o"
fi
g++ $flags -shared -Wl,-soname,libcuda.so.1 "$here"/{recorder,driver,runtime}.cpp $live -o "$out/libcuda.so.1" -ldl -lpthread
g++ $flags -shared -Wl,-soname,libcublasLt.so.13 -I"$here" "$here/cublaslt.cpp" -o "$out/libcublasLt.so.13" -L"$out" \
    -l:libcuda.so.1
g++ $flags -shared -Wl,-soname,libcublas.so.13 -I"$here" "$here/cublas.cpp" -o "$out/libcublas.so.13" -L"$out" \
    -l:libcuda.so.1
g++ -std=c++20 -O2 -Wall -Wextra -shared -fPIC "$here/memory.cpp" -o "$out/libmemory.so" -ldl
[ -n "$ONLY_STAND_INS" ] && exit
mkdir -p "$obj"
[ -f "$obj/runtime.o" ] || (cd "$orig" && "$here/host_only.sh" src/ds41_tp4_runtime.cu "$obj/runtime.o")
[ -f "$obj/vision.o" ] || (cd "$orig" && INC="-I$here -I. -Ivision" "$here/host_only.sh" "$here/vision.cu" \
    "$obj/vision.o")
python3 "$here/names.py" "$orig/include/ds41_tp4_runtime.hpp" > "$out/names.inc"
defs="-DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1"
cd "$orig"
for f in src/pack_vmm_loader.cpp src/ds41_glp.cpp vision/ds41_vision_loader.cpp; do g++ -std=c++17 -O1 -g $defs $inc -I. -Iinclude -c $f -o \
    "$out/$(basename $f .cpp).o"; done
# v0.19.0's runtime also needs these. For four nodes it only links them.
more=
for f in gb10_display_carveout tp2_expert_offload vision_nvme_offload; do
    [ -f src/$f.cpp ] || continue
    g++ -std=c++17 -O1 -g $defs $inc -I. -Iinclude -c src/$f.cpp -o "$out/$f.o"; more="$more $out/$f.o"
done
# And v0.20.0's needs the kernels that find out which pages of memory are fast together.
if [ -f src/ds41_page_kinds.cu ]; then
    [ -f "$obj/kinds.o" ] || "$here/host_only.sh" src/ds41_page_kinds.cu "$obj/kinds.o"
    more="$more $obj/kinds.o"
fi
INC="-I$out -I$here" "$here/host_only.sh" "$here/original.cu" "$out/original.o"
if [ -n "$RING" ]; then
    sed '/06_cluster_mesh.cuh/q' src/ds41_engine.cu > "$out/mesh.inc"
    [ -z "$SPARKNET" ] || cables="-DDS41_HAS_SPARKNET=1 -I$SPARKNET/include"
    [ -f "$obj/mesh.o" ] || INC="-I$out -I$here -I$here/verbs -Isrc $cables" "$here/host_only.sh" "$here/mesh.cu" \
        "$obj/mesh.o"
    for f in gpu_direct_ring rdma_direct4; do
        # v0.19.0's calls for thread domains are for two nodes, and the stand-in has none of them.
        g++ -std=c++17 -O1 -g -DDS41_ROCE_DISABLE_TD_VERBS $defs $inc -I"$here/verbs" -I. -Iinclude -c src/$f.cpp -o "$out/$f.o"
    done
    g++ -std=c++17 -O1 -g -I"$here/verbs" -shared -fPIC -Wl,-soname,libibverbs.so.1 "$here/verbs/standin.cpp" -o \
        "$out/libibverbs.so.1" -lpthread
    [ -z "$SPARKNET" ] || { "$here/verbs/sparknet.sh" "$SPARKNET" "$out"; library=-l:libsparknet_roce.so; }
    ring="$obj/mesh.o $out/gpu_direct_ring.o $out/rdma_direct4.o $library -l:libibverbs.so.1"
fi
g++ $MORE -rdynamic "$out"/{original,pack_vmm_loader,ds41_glp,ds41_vision_loader}.o "$obj"/{runtime,vision}.o $more -L"$out" $ring -l:libcuda.so.1 \
    -Wl,-rpath,"$out" -ldl -lpthread -o "$out/original"
