#!/bin/bash
# Linux, as for the mover tests. Use the ds41-fast checkout in upstreams.json and a sparse filesystem.
# No GPU, RDMA devices or model weights. The libraries of tests/trace stand in for both devices.
set -euo pipefail
cd "$(dirname "$0")/.."
orig=$(realpath "$1")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ONLY_STAND_INS=1 tests/trace/build.sh "$orig" "$work" "$work"
g++ -std=c++17 -O2 -Itests/trace/verbs -shared -fPIC -Wl,-soname,libibverbs.so.1 tests/trace/verbs/standin.cpp \
    -o "$work/libibverbs.so.1" -lpthread
g++ -std=c++20 -O2 -I"$orig/include" -I/usr/local/cuda/include tests/engram_rows.cpp -o "$work/make"
PYTHONPATH="$orig/pack" python3 -Bc \
    'import export_engram_hash_1214 as e, sys; sys.stdout.buffer.write(e.frozen_fixture())' > "$work/engram_hash_meta_1214.bin"
program=$(cd mover && RUSTC_BOOTSTRAP=1 cargo test --locked --lib --no-run --message-format=json | python3 -c '
import json, sys
for line in sys.stdin:
    event = json.loads(line)
    if event.get("executable"): print(event["executable"])')
test -x "$program"
cd "$work"
./make
mkdir missing
ln -s ../engram_hash_meta_1214.bin missing/
run() {
    local name=$1 pid rank result=0 pids=()
    "$program" --ignored --list | grep -Fx "$name: test"
    export RING_SEA="$work/sea-$2" ENGRAM_PORT=$((12000 + $$ % 20000 + $2))
    for rank in 0 1 2 3; do
        RING_RANK=$rank LD_LIBRARY_PATH="$work" timeout 120 "$program" --ignored --exact "$name" >"rank$rank.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || result=1; done
    cat rank*.log
    return "$result"
}
run engram::rows::tests::packed_rows_on_four_ranks 0
run ring::votes_on_four_ranks 200
