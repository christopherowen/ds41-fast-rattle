#!/bin/bash
# mover-arm64.sh STEP...: makes the mover for the Sparks, whose processors are ARM64, on an x86-64 computer. It runs in
# the container of cuda-oxide and needs no network. The steps, in this order:
#   std      Rust's library for ARM64, from the sources in the toolchain
#   build    the mover and its test programs, with the kernels
#   mover    only the mover, `bells`, `both_ways`, `sorted` and `digests`, which takes two minutes if no kernel has changed
#   library  the stand-ins for CUDA's driver, cuBLASLt and libibverbs, and those in which the ring's kernels really run.
#            If ORIG is the tree of ds41-fast, also what `four.py engram` needs. If SPARKNET is that of
#            dgx-spark-networking at v0.8.0, also its library for a ring of cables
#   parts    the tests of the disk, the ring and the Engram, and their programs, without kernels
#   pack     `try_pack`, which says whether the mover can start with a pack. It takes seconds and has no kernels
#   pictures the program that reads images for rank 0. It takes seconds too
#   rows     after these two, with ORIG and the kernels of `streams` in STREAMS: what `tests/trace/engram/run.py gpu` needs
#            on a Spark, and `try_tables`
#   check    what the programs need of a computer, and whether their kernels are those of KERNELS, a program built here
#
# ARM64 is a folder with
#   rustup   a toolchain with its sources: lib/rustlib/src. `std` adds the library for ARM64 to it
#   sysroot  usr/aarch64-linux-gnu and usr/lib/gcc-cross/aarch64-linux-gnu of Ubuntu's packages gcc-aarch64-linux-gnu
#            and libc6-dev-arm64-cross
# It gets `target` with the programs, `lib` and `live` with the stand-ins, `parts`, `pack`, `pictures` and `rows`. CUDA_OXIDE_BACKEND
# is as for other builds.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); at=$(realpath "$ARM64"); host=aarch64-unknown-linux-gnu; version=1.99.1
export RUSTUP_HOME=$at/rustup RUSTC_BOOTSTRAP=1
rust=$RUSTUP_HOME/toolchains/$version-x86_64-unknown-linux-gnu; there=$rust/lib/rustlib/$host/lib
cross="--target=aarch64-linux-gnu --sysroot=$at/sysroot"

# Rust calls this instead of gcc. It knows by the name's end which options that takes.
linker=$at/bin/aarch64-linux-gnu-clang; mkdir -p "$at/bin"
printf '#!/bin/sh\nexec clang %s -fuse-ld=lld "$@"\n' "$cross" > "$linker"; chmod +x "$linker"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=$linker

std() {
  local work; work=$(mktemp -d)
  mkdir -p "$work/src" "$there"
  printf '%s\n' '[package]' 'name = "empty"' 'version = "0.0.0"' 'edition = "2024"' '[profile.release]' \
    'codegen-units = 1' 'debug = 1' > "$work/Cargo.toml"
  : > "$work/src/lib.rs"
  # The toolchain has the few crates that its library uses. The flags are those of its profile `dist`, which makes what
  # rustup would download.
  (cd "$work" && export RUSTFLAGS="-Cembed-bitcode=yes -Zunstable-options -Cforce-frame-pointers=non-leaf" \
    && cargo +$version build --release --offline --target $host -Zbuild-std=std,panic_unwind,test \
      --config 'source.crates-io.replace-with="own"' \
      --config "source.own.directory=\"$rust/lib/rustlib/src/rust/library/vendor\"")
  rm -f "$there"/*
  cp "$work/target/$host/release/deps"/*.rlib "$there/"
  rm -f "$there"/libempty-*; rm -rf "$work"
  ls "$there"
}

build() {
  # bindgen reads CUDA's headers for the driver as ARM64 programs see them.
  local headers=$at/sysroot/usr/aarch64-linux-gnu/include
  export BINDGEN_EXTRA_CLANG_ARGS_aarch64_unknown_linux_gnu="--sysroot=$at/sysroot -isystem $headers"
  cd "$here/mover"
  cargo +$version oxide build --arch sm_121a --cargo-target-dir "$at/target" -- --release --target $host --offline "$@"
  # With the kernels as machine code, what was checked of them holds for one version of ptxas only.
  [ "${CUDA_OXIDE_EMBED:-ptx}" = ptx ] || made_by_ptxas "$@"
}

made_by_ptxas() {
  local made=$at/target/$host/release name programs=()
  for name in ${*:-mover traced bells digests}; do [ "$name" = --bin ] || programs+=("$made/$name"); done
  # A program that isn't right doesn't stay where somebody would take it.
  python3 -I "$here/tools/ptxas.py" "${programs[@]}" || { rm -f "${programs[@]}"; return 1; }
}

mover() { build --bin mover --bin bells --bin both_ways --bin sorted --bin digests; }

library() {
  # Ubuntu's packages have libstdc++ for ARM64, but its headers only for this computer. They are the same.
  local flags="$cross -fuse-ld=lld -g -Wall -Wextra -Wno-unused-parameter -fPIC -nostdinc++
    -isystem /usr/include/c++/13 -isystem /usr/include/x86_64-linux-gnu/c++/13 -nostdlib++"
  local cpp=$at/sysroot/usr/aarch64-linux-gnu/lib/libstdc++.so.6 traces=$here/tests/trace folder live
  local exact="-std=c++20 -O2 -frounding-math -ffp-contract=off -w"
  local cuda="-std=c++17 -O1 -I/usr/local/cuda/include -I/usr/local/cuda/include/cccl"
  mkdir -p "$at/lib" "$at/live/verbs" "$at/outside"
  clang++ $flags $exact -c "$here/tests/ptx/interpret.cpp" -o "$at/live/interpret.o"
  # The same with the interpreter in QEMU, and not in the program.
  clang++ $flags -std=c++20 -O2 -c "$traces/outside.cpp" -o "$at/outside/interpret.o"
  g++ $exact -march=native -fPIC -shared -static-libstdc++ -static-libgcc "$traces/inside_qemu.cpp" \
    "$here/tests/ptx/interpret.cpp" -o "$at/outside/inside_qemu.so" -lpthread
  for folder in lib live outside; do
    live=; [ $folder = lib ] || live="$traces/live.cpp $traces/sends.cpp $traces/sums.cpp $at/$folder/interpret.o"
    clang++ $flags $cuda -shared -Wl,-soname,libcuda.so.1 "$traces"/{recorder,driver,runtime}.cpp $live "$cpp" \
      -o "$at/$folder/libcuda.so.1"
    clang++ $flags $cuda -shared -Wl,-soname,libcublasLt.so.13 -I"$traces" "$traces/cublaslt.cpp" "$cpp" \
      -L"$at/$folder" -l:libcuda.so.1 -o "$at/$folder/libcublasLt.so.13"
  done
  clang++ $flags -std=c++17 -O2 -Wno-format -shared -I"$traces/verbs" -Wl,-soname,libibverbs.so.1 \
    "$traces/verbs/standin.cpp" "$cpp" -o "$at/live/verbs/libibverbs.so.1"
  clang++ $flags -std=c++17 -O2 -shared "$traces/verbs/slow.cpp" "$cpp" -o "$at/live/verbs/libslow.so"
  cp "$at/live/verbs/libibverbs.so.1" "$at/lib/"
  # For the store of the Engram's rows: another free memory, and a disk that a container has too.
  clang++ $flags -std=c++20 -O2 -shared "$traces/memory.cpp" "$cpp" -o "$at/live/libmemory.so"
  cp "$at/live/libmemory.so" "$at/lib/"
  clang++ $flags -std=c++20 -O2 -U_FORTIFY_SOURCE -shared "$traces/disk/standin.cpp" "$cpp" -o "$at/live/libdisk.so"
  if [ -n "${SPARKNET:-}" ]; then
    # As in `tests/trace/verbs/sparknet.sh`. Clang also warns of unused functions if they are inline, and gcc doesn't.
    local file made=()
    for file in _roce_proxy _roce_config; do
      clang $cross -O2 -g -std=gnu11 -Wall -Wextra -Werror -Wno-unused-function -fPIC \
        -I"$SPARKNET/include" -I"$traces/verbs" -c "$SPARKNET/sparknet/oneshot/$file.c" -o "$at/live/$file.o"
      made+=("$at/live/$file.o")
    done
    clang $cross -fuse-ld=lld -shared "${made[@]}" -L"$at/lib" -l:libibverbs.so.1 -o "$at/live/verbs/sparknet_real.so"
    clang++ $flags -std=c++17 -O2 -shared -I"$traces/verbs" -I"$SPARKNET/include" "$traces/verbs/sparknet_log.cpp" \
      "$cpp" -Wl,-soname,libsparknet_roce.so -o "$at/live/verbs/libsparknet_roce.so"
  fi
  [ -n "${ORIG:-}" ] || return 0
  # What `four.py engram` needs beside the tables, as in `tests/trace/engram/build.sh`.
  local engram="$flags -std=c++20 -O2 -isystem /usr/local/cuda/include -I$at/live -I$ORIG -I$ORIG/include"
  sed -n '/^inline float host_ue8m0_to_float/,/^}/p; /^inline float host_fp8_e4m3_to_float/,/^}/p' \
    "$ORIG/src/engine/07_engram_store.cuh" > "$at/live/decode.inc"
  clang++ $engram "$traces/engram/files.cpp" "$cpp" -o "$at/live/files"
  clang++ $engram -shared "$traces/engram/kernel.cpp" "$cpp" -o "$at/live/libkernel.so"
}

parts() {
  local part made
  rm -rf "$at/parts"; mkdir -p "$at/parts"
  for part in disk ring engram; do
    cd "$here/mover-$part"
    cargo +$version build --release --target $host --offline --target-dir "$at/target/parts" --bins
    # The tests have a number in their names.
    cargo +$version test --release --target $host --offline --target-dir "$at/target/parts" --no-run \
      --message-format json | grep '"test":true' | grep -o '"executable":"[^"]*"' | cut -d'"' -f4 | grep /deps/ |
      while read -r made; do cp "$made" "$at/parts/$part-$(basename "${made%-*}")-test"; done
  done
  find "$at/target/parts/$host/release" -maxdepth 1 -type f -executable -exec cp {} "$at/parts/" \;
  ls "$at/parts"
}

pack() { small mover-pack pack try_pack; }

pictures() { small pictures pictures pictures; }

# small CRATE FOLDER PROGRAM
small() {
  cd "$here/$1"
  cargo +$version build --release --target $host --offline --target-dir "$at/target/$2" --bin "$3"
  rm -rf "${at:?}/$2"; mkdir -p "$at/$2"
  cp "$at/target/$2/$host/release/$3" "$at/$2/"
  echo "$3 needs $(readelf -d "$at/$2/$3" | grep NEEDED | grep -o '\[.*\]' | tr -d '\n') and" \
    "$(readelf -V "$at/$2/$3" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1)"
}

rows() {
  local made=$at/rows trace=$here/tests/trace/engram x86 cpp=$at/sysroot/usr/aarch64-linux-gnu/lib/libstdc++.so.6
  x86=$(mktemp -d); rm -rf "$made"; mkdir -p "$made"
  # The two kernels are the same for every processor.
  bash "$trace/build.sh" "$ORIG" "$x86" "${STREAMS:-$here/kernels/streams/ds41_streams.ptx}"
  cp "$x86"/{cpp,rust}.cubin "$at/live"/{files,libdisk.so} "$at/live/verbs/libibverbs.so.1" \
    "$at/parts"/{engram_rank,try_tables} "$trace/run.py" "$made/"
  # CUDA has an empty library with the driver's names for this computer. This makes the same for ARM64.
  nm -D --defined-only /usr/local/cuda/lib64/stubs/libcuda.so | awk '$2 == "T" { print "void " $3 "(void) {}" }' > "$x86/names.c"
  clang $cross -fuse-ld=lld -shared -fPIC -Wl,-soname,libcuda.so.1 "$x86/names.c" -o "$x86/libcuda.so.1"
  clang++ $cross -fuse-ld=lld -std=c++20 -O2 -Wall -Wextra -nostdinc++ -isystem /usr/include/c++/13 \
    -isystem /usr/include/x86_64-linux-gnu/c++/13 -nostdlib++ -isystem /usr/local/cuda/include -I"$x86" \
    "$trace/gpu.cpp" "$cpp" -L"$x86" -l:libcuda.so.1 -o "$made/gpu"
  rm -rf "$x86"; ls "$made"
}

check() {
  local each made=$at/target/$host/release
  for each in "$made"/{mover,traced,bells,both_ways,sorted,digests}; do
    echo "$each needs $(readelf -d "$each" | grep NEEDED | grep -o '\[.*\]' | tr -d '\n') and" \
      "$(readelf -V "$each" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1)"
    python3 "$here/tests/ptx/same.py" "$KERNELS" "$each"
  done
}

for step in "$@"; do "$step"; done
