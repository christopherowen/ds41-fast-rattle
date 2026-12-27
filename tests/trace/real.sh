#!/bin/bash
# In the container: real.sh BUILT OBJ PACKS TRACED OUT compares what the mover and ds41-fast ask of CUDA for the same
# work as each rank, if both have their real ring. BUILT and OBJ are what `build.sh` makes with RING=1, PACKS has
# `rank0.ds41` to `rank3.ds41`, and TRACED is the mover's program. OUT gets the traces `ring_cpp.0.txt` to
# `ring_cpp.3.txt`, and `ring_rust.0.txt` and so on.
#
# With CABLES=1 both are in a ring of cables. Then BUILT and OBJ are from `build.sh` with RING=1 and SPARKNET.
#
# No kernel runs, so nothing goes over the ring but what the hosts say to each other. The mover needs all four ranks for
# that. ds41-fast has its own collectives here, and `hooks.hpp` answers for the hosts. SET has settings for both, as for `run.sh`.
set -e
here=$(cd "$(dirname "$0")" && pwd); built=$1; obj=$2; packs=$3; traced=$4; out=$5
ranks() { python3 "$here/ranks.py" "$@"; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [ -n "$CABLES" ]; then
    python3 "$here/verbs/ring_map.py" > "$work/map.json"
    cables="DS41_SPARKNET_MAP=$work/map.json RING_CABLES=1 SPARKNET_REAL=$(realpath "$built")/sparknet_real.so"
fi
# Old traces of ds41-fast are only good for the program that made them.
if [ ! "$out/ring_cpp.3.txt" -nt "$built/original" ]; then
    ranks env TRACE_RING="$work" "SET=$SET RING_SEA=$work/sea_cpp RING_RANK={rank} $cables" "$here/run.sh" "$built" \
        "$obj" "$packs/rank{rank}.ds41" "$out/ring_cpp.{rank}.txt" "$built/original"
fi
ranks env TRACE_RING="$work" "SET=$SET RING_SEA=$work/sea RING_RANK={rank} $cables" "$here/run.sh" "$built" "$obj" \
    "$packs/rank{rank}.ds41" "$out/ring_rust.{rank}.txt" "$traced"
python3 "$here/compare.py" "$out/ring_cpp.{rank}.txt" "$out/ring_rust.{rank}.txt" --more real "${@:6}"
# No slot of the ring may be written to while another rank still reads it.
python3 "$here/slots_test.py"
for trace in ring_cpp ring_rust; do
    echo "== $trace"
    python3 "$here/slots.py" "$out/$trace.{rank}.txt"
done
