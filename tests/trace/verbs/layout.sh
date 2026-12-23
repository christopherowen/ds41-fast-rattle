#!/bin/bash
# Compares our header with the one that is installed. Needs libibverbs-dev, and no card.
set -e
here=$(cd "$(dirname "$0")" && pwd); out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
g++ -std=c++20 -Wno-invalid-offsetof -I"$here" "$here/layout.cpp" -o "$out/ours"
g++ -std=c++20 -Wno-invalid-offsetof "$here/layout.cpp" -o "$out/real"
"$out/ours" > "$out/ours.txt"; "$out/real" > "$out/real.txt"
diff "$out/ours.txt" "$out/real.txt" && echo "the same: $(wc -l < "$out/real.txt") places, numbers and types"
