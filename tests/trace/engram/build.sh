#!/bin/bash
# build.sh ORIG OUT: builds what run.py needs into the folder OUT, but for `engram_rank`. ORIG is the tree of ds41-fast.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; out=$2
mkdir -p "$out"
g++ -std=c++20 -O2 -Wall -I"$orig" -I"$orig/include" "$here/files.cpp" -o "$out/files"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/../verbs" -shared -fPIC -Wl,-soname,libibverbs.so.1 \
    "$here/../verbs/standin.cpp" -o "$out/libibverbs.so.1" -lpthread
g++ -std=c++20 -O2 -Wall -Wextra -U_FORTIFY_SOURCE -shared -fPIC "$here/../disk/standin.cpp" -o "$out/libdisk.so" -ldl
