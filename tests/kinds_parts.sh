#!/bin/sh
# kinds_parts.sh DS41 OUT: copies the parts of the C++ that give memory pages away, as they are, for
# tests/kinds_diff.cpp. What they call of CUDA has a stand-in there.
set -eu
mkdir -p "$2"
sed -n '/^struct Failed/,/^CUmemAllocationProp on_this_gpu/{/^CUmemAllocationProp/!p;}
    /^\/\/ The most pages with a handle each/,/^}/p
    /^size_t sum(/,/^\/\/ Runs `make` on new pages/{/^\/\/ Runs/!p;}' "$1/src/ds41_page_kinds.cu" > "$2/kinds_build.inc"
sed -n '/^int read_in_layer(/,/^}/p' "$1/src/pack_vmm_loader.cpp" > "$2/kinds_layer.inc"
