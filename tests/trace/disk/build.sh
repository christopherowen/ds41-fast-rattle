#!/bin/bash
# build.sh ORIG OUT: builds the stand-in for io_uring and ds41-fast's readers from its tree ORIG into the folder OUT.
set -e
here=$(cd "$(dirname "$0")" && pwd); orig=$1; out=$2
# With fortified calls the C library's own names would be hidden behind others, which the stand-in doesn't know.
flags="-std=c++20 -O2 -g -Wall -Wextra -U_FORTIFY_SOURCE"
mkdir -p "$out"
g++ $flags -shared -fPIC "$here/standin.cpp" -o "$out/libdisk.so" -ldl
build() {
    g++ $flags -Wno-unused-parameter -Wno-missing-field-initializers -I"$orig" -I"$orig/include" \
        "$here/original.cpp" "$@" -lpthread
}
build -o "$out/original"
# ds41-fast asks `#if defined(IORING_OP_ASYNC_CANCEL)`, but that is no macro, so it never cancels anything. This one
# does.
build -DIORING_OP_ASYNC_CANCEL=IORING_OP_ASYNC_CANCEL -o "$out/original_cancels"
