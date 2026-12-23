#!/bin/bash
# In the container, in the original's tree: host_only.sh FILE.cu OUT.o compiles for the host only. The GPU's code is
# left empty, since nothing runs it. OUT.o.ptx gets the kernels with their parameters. MORE is for the compiler, such as
# --coverage for `lines.py`.
set -e
src=$1; out=$(realpath -m "$2"); name=$(basename "$src" .cu); work=$(mktemp -d)
root=/usr/local/cuda; inc="$INC -I. -Iinclude -I$root/targets/x86_64-linux/include -isystem \
    $root/targets/x86_64-linux/include/cccl"
defs="-DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 $DEFS -D__CUDACC_VER_MAJOR__=13 -D__CUDACC_VER_MINOR__=5 \
    -D__CUDACC_VER_BUILD__=79 -D__CUDA_API_VER_MAJOR__=13 -D__CUDA_API_VER_MINOR__=5 \
    -D__NVCC_DIAG_PRAGMA_SUPPORT__=1 -D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1"
arch="-D__CUDA_ARCH__=1210 -D__CUDA_ARCH_FEAT_SM121_ALL -D__CUDA_ARCH_SPECIFIC__=1210 \
    -D__CUDA_ARCH_FAMILY_SPECIFIC__=1210 -D__CUDA_ARCH_LIST__=1210"
fe="--c++17 --static-host-stub --device-hidden-visibility --gnu_version=130300 --display_error_number \
    --orig_src_file_name $src --orig_src_path_name $src --allow_managed"
gcc -std=c++17 -D__CUDA_ARCH_LIST__=1210 -E -x c++ -D__CUDACC__ -D__NVCC__ -O1 $inc $defs -include cuda_runtime.h \
    -m64 "$src" -o $work/host.ii
$root/bin/cudafe++ $fe --m64 --parse_templates --gen_c_file_name $work/k.cudafe1.cpp --stub_file_name \
    k.cudafe1.stub.c --gen_module_id_file --module_id_file_name $work/id --simt-only $work/host.ii
gcc -std=c++17 $arch -E -x c++ -DCUDA_DOUBLE_MATH_FUNCTIONS -D__CUDACC__ -D__NVCC__ -O1 $inc $defs -include \
    cuda_runtime.h -m64 "$src" -o $work/gpu.ii
# The front end writes the stubs. Then the optimizer would run for minutes, for code that nobody needs.
$root/nvvm/bin/cicc $fe -arch compute_121a -m64 --no-version-ident -ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1 \
    --include_file_name k.fatbin.c -tused --module_id_file_name $work/id --gen_c_file_name $work/k.cudafe1.c \
    --stub_file_name $work/k.cudafe1.stub.c --gen_device_file_name $work/k.cudafe1.gpu $work/gpu.ii --simt-only \
    --Ofast-compile=max -o $work/k.ptx || echo "cicc: $?"
printf '.version 9.0\n.target sm_121a\n.address_size 64\n' > $work/empty.ptx
$root/bin/fatbinary -64 "--image3=kind=ptx,sm=121a,file=$work/empty.ptx" --embedded-fatbin=$work/k.fatbin.c
# Unused bytes in structs are zero, or two runs would differ in them.
gcc -std=c++17 $arch -c -x c++ -DCUDA_DOUBLE_MATH_FUNCTIONS -O1 -g1 -Wno-psabi -ftrivial-auto-var-init=zero $MORE $inc \
    -I$work $defs -m64 $work/k.cudafe1.cpp -o "$out"
cp $work/k.cudafe1.stub.c "$out.stub.c"; cp $work/k.ptx "$out.ptx" || true
rm -rf $work
