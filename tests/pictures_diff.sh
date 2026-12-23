#!/bin/bash
# pictures_diff.sh FRONT NAME ARGS...: builds tests/pictures_NAME.rs with `pictures` and the original's code, and runs
# it with the path of the program and ARGS. FRONT is the folder of the original's server.
set -e
here=$(cd "$(dirname "$0")" && pwd); front=$(cd "$1" && pwd) name=$2; shift 2
(cd "$here/../pictures" && cargo build --release --offline --quiet)
made=$here/../pictures/target/diff; mkdir -p "$made"
python3 "$here/original.py" "$front/src" "$here/pictures_$name.rs" > "$made/original.rs"
# What the original doesn't set is 0 here, and not what was in memory before.
gcc -O2 -std=c11 -w -ftrivial-auto-var-init=zero -DDECODE="\"$front/img/decode.c\"" \
  -c "$here/pictures_original.c" -o "$made/original.o"
ORIGINAL="$made/original.rs" rustc --edition 2024 -O -A warnings -L "$here/../pictures/target/release" \
  --extern pictures="$here/../pictures/target/release/libpictures.rlib" -C link-arg="$made/original.o" -C link-arg=-lm \
  -o "$made/$name" "$here/pictures_$name.rs"
"$made/$name" "$here/../pictures/target/release/pictures" "$@"
