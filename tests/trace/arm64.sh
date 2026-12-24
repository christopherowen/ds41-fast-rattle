#!/bin/bash
# arm64.sh ARM64 KIND ...: runs what `tools/mover-arm64.sh` made in the folder ARM64, with the stand-ins, under QEMU.
#   program PROGRAM           prints the path of a script that runs PROGRAM of the mover, for `run.sh ARM64/lib ...`
#   rings X86 [ARGUMENTS...]  verbs/run.py with ranks of both processors. X86 has `ring_rank` and `libibverbs.so.1` of
#                             an x86-64 build, which takes the place of ds41-fast in the kinds `mixed` and `same`
#   machine KERNEL COMMAND    COMMAND in an emulated computer with that kernel, in a folder with `bin`, `lib`, `parts`
#                             and `tests/trace`. The Sparks' kernel has pages of 64 KiB. It needs `boot.sh` in PATH
# The first two need qemu-aarch64. It gives a program the pages and the order of memory of the computer that it runs on,
# so neither shows a mistake about these. The third has the right pages, but no ARM processor's order of memory either.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); at=$(realpath "$1") kind=$2; shift 2
qemu="qemu-aarch64 -L $at/sysroot/usr/aarch64-linux-gnu -E LD_LIBRARY_PATH=$at/lib"
script() { # NAME PROGRAM
  mkdir -p "$at/qemu"
  printf '#!/bin/sh\nunset LD_LIBRARY_PATH\nexec %s %s "$@"\n' "$qemu" "$2" > "$at/qemu/$1"; chmod +x "$at/qemu/$1"
}
case $kind in
  program) script "$1" "$at/target/aarch64-unknown-linux-gnu/release/$1"; echo "$at/qemu/$1";;
  rings)
    script ring_rank "$at/parts/ring_rank"; folder=$(mktemp -d)
    cp "$1/libibverbs.so.1" "$at/qemu/ring_rank" "$folder/"; cp "$1/ring_rank" "$folder/original"; shift
    python3 "$here/verbs/run.py" "$folder" "$@";;
  machine)
    folder=$(mktemp -d); mkdir -p "$folder"/{bin,parts,tests}
    cp -rL "$at/lib" "$folder/lib"
    cp -L "$at/sysroot/usr/aarch64-linux-gnu/lib"/{libstdc++.so.6,libgcc_s.so.1} "$folder/lib/"
    cp "$at/target/aarch64-unknown-linux-gnu/release"/{mover,traced} "$folder/bin/"
    if [ -d "$at/parts" ]; then cp "$at/parts"/* "$folder/parts/"; fi
    cp -r "$here" "$folder/tests/trace"
    # `run.sh` names these.
    : > "$folder/runtime.o.ptx"; : > "$folder/lib/original.o.ptx"
    boot.sh "$1" "$folder" "$2";;
  *) sed -n 2,10p "$0"; exit 1;;
esac
