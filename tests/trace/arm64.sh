#!/bin/bash
# arm64.sh ARM64 KIND ...: runs what `tools/mover-arm64.sh` made in the folder ARM64, with the stand-ins, under QEMU.
#   program PROGRAM           prints the path of a script that runs PROGRAM of the mover, for `run.sh ARM64/lib ...`
#   live PROGRAM              the same with the stand-ins in which kernels run, see `live.cpp`, for `bells`
#   rings X86 [ARGUMENTS...]  verbs/run.py with ranks of both processors. X86 is what `verbs/build.sh` made. Without its
#                             `original` the x86-64 `ring_rank` there takes the place of ds41-fast
#   four CARDS_RUN PACKS TABLES [ARGUMENTS...]  four.py with ARM64 programs. CARDS_RUN and TABLES are as for `four.sh`,
#                             and PACKS has the four packs
#   machine KERNEL COMMAND    COMMAND in an emulated computer with that kernel, in a folder with `bin`, `lib`, `parts`,
#                             `tests/trace`, and `four` for four.py. The packs go into `/tmp/pack` there: `fake_pack.py`
#                             makes them. A kernel `...-64k` has pages of 64 KiB. It needs `boot.sh` in PATH
# In `live` and `four`, what stands for the GPU runs outside of the emulation, see `outside.hpp`. In the last it can't.
# All but the last need qemu-aarch64. It gives a program the pages and the order of memory of the computer on which it
# runs, so it shows no mistake about these. The last has the right pages, but no ARM processor's order of memory either.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); at=$(realpath "$1") kind=$2; shift 2
root="-L $at/sysroot/usr/aarch64-linux-gnu"; qemu="qemu-aarch64 $root -E LD_PRELOAD=\$p -E LD_LIBRARY_PATH=$at/lib"
script() { # NAME PROGRAM
  mkdir -p "$at/qemu"
  # The shell and QEMU can't use the library that `run.sh` preloads, but the program has to.
  printf '#!/bin/sh\np=$LD_PRELOAD; unset LD_PRELOAD LD_LIBRARY_PATH\nexec %s %s "$@"\n' "$qemu" "$2" > "$at/qemu/$1"
  chmod +x "$at/qemu/$1"
}
four() { # FOLDER: what `four.sh` would fill, but for the packs, the programs and `cards_run`
  mkdir -p "$1"; cp -r "$at/live"/{libcuda.so.1,libcublasLt.so.13,libmemory.so,verbs} "$1/"
  printf 'MemTotal: 125513728 kB\nMemFree: 32000000 kB\nMemAvailable: 32000000 kB\n' > "$1/meminfo"
}
case $kind in
  program) script "$1" "$at/target/aarch64-unknown-linux-gnu/release/$1"; echo "$at/qemu/$1";;
  live)
    qemu="env LD_PRELOAD=$at/outside/inside_qemu.so qemu-aarch64 -B 0 $root -U LD_PRELOAD"
    qemu+=" -E LD_LIBRARY_PATH=$at/outside"
    script "$1.live" "$at/target/aarch64-unknown-linux-gnu/release/$1"; echo "$at/qemu/$1.live";;
  rings)
    # All of X86 comes along. Its `ring_rank` takes the place of ds41-fast, unless there is a ring of that too.
    folder=$(mktemp -d); find "$(realpath "$1")" -maxdepth 1 -type f ! -name ring_rank -exec ln -s {} "$folder/" \;
    [ -e "$folder/original" ] || ln -s "$(realpath "$1")/ring_rank" "$folder/original"; shift
    # QEMU's own libraries aren't these, and an ARM64 program needs ARM64's.
    printf '#!/bin/sh\nunset LD_LIBRARY_PATH\nexec qemu-aarch64 %s -E LD_LIBRARY_PATH=%s %s %s "$@"\n' "$root" \
      "$at/live/verbs" "-E SPARKNET_REAL=$at/live/verbs/sparknet_real.so" "$at/parts/ring_rank" > "$folder/ring_rank"
    chmod +x "$folder/ring_rank"
    python3 "$here/verbs/run.py" "$folder" "$@";;
  four)
    folder=$(mktemp -d); four "$folder"; ln -s "$(realpath "$2")" "$folder/pack"; cp "$1" "$folder/cards_run"
    # Beside the tables, `four.py` looks for the stand-in for the disk.
    mkdir "$folder/tables"; ln -s "$(realpath "$3")"/* "$folder/tables/"; shift 3
    for each in "$at/live"/{libdisk,libkernel}.so; do
      if [ -f "$each" ]; then rm -f "$folder/tables/${each##*/}"; cp "$each" "$folder/tables/"; fi
    done
    # It says what ds41-fast gives, so it has to be as new as `libkernel.so`. The one with the tables may be older.
    if [ -f "$at/live/files" ]; then
      rm -f "$folder/tables/files"; script files "$at/live/files"; cp "$at/qemu/files" "$folder/tables/"
    fi
    cp "$at/outside/libcuda.so.1" "$folder/"
    for each in mover ringed; do
      # The shell and QEMU can't use the libraries that `four.py` names, but the program has to.
      printf '#!/bin/sh\np=$LD_PRELOAD l=$LD_LIBRARY_PATH; unset LD_PRELOAD LD_LIBRARY_PATH\nexec %s %s "$@"\n' \
        "env LD_PRELOAD=$at/outside/inside_qemu.so qemu-aarch64 -B 0 $root -E LD_PRELOAD=\$p -E LD_LIBRARY_PATH=\$l" \
        "$at/target/aarch64-unknown-linux-gnu/release/$each" > "$folder/$each"; chmod +x "$folder/$each"
    done
    python3 "$here/four.py" "$folder" "$@";;
  machine)
    folder=$(mktemp -d); mkdir -p "$folder"/{bin,parts,tests}
    cp -rL "$at/lib" "$folder/lib"
    cp -L "$at/sysroot/usr/aarch64-linux-gnu/lib"/{libstdc++.so.6,libgcc_s.so.1} "$folder/lib/"
    cp "$at/target/aarch64-unknown-linux-gnu/release"/{mover,traced} "$folder/bin/"
    if [ -d "$at/parts" ]; then cp "$at/parts"/* "$folder/parts/"; fi
    cp -r "$here" "$folder/tests/trace"
    four "$folder/four"; cp "$folder/lib"/{libstdc++.so.6,libgcc_s.so.1} "$folder/four/"
    cp "$at/target/aarch64-unknown-linux-gnu/release"/{mover,ringed} "$folder/four/"
    cp "$here/cards.py" "$folder/four/cards_run"; ln -s /tmp/pack "$folder/four/pack"
    # `run.sh` names these.
    : > "$folder/runtime.o.ptx"; : > "$folder/lib/original.o.ptx"
    boot.sh "$1" "$folder" "$2";;
  *) sed -n 2,10p "$0"; exit 1;;
esac
