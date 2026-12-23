#!/bin/bash
# rust_diff.sh FRONT/src NAME PROGRAM ARGS...: builds tests/NAME_diff.rs with the parts of the original that it names, and
# compares them with PROGRAM, the executable of tests/NAME_run. FRONT is the folder of the original's server.
set -e
here=$(cd "$(dirname "$0")" && pwd); front=$1 name=$2 program=$3; shift 3
made=$(mktemp -d); trap 'rm -rf "$made"' EXIT
python3 "$here/original.py" "$front" "$here/${name}_diff.rs" > "$made/original.rs"
ORIGINAL="$made/original.rs" rustc --edition 2021 -O -A warnings -o "$made/diff" "$here/${name}_diff.rs"
"$made/diff" "$program" "$@"
