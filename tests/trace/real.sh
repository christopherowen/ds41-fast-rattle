#!/bin/bash
# In the container: real.sh BUILT OBJ PACKS TRACED OUT compares what the mover and ds41-fast ask of CUDA for the same work
# if both have their real ring. BUILT and OBJ are what `build.sh` makes with RING=1, PACKS has `rank0.ds41` to
# `rank3.ds41`, and TRACED is the mover's program. OUT gets the traces `ring_cpp.txt` and `ring_rust.txt`.
#
# No kernel runs, so nothing goes over the ring but what the hosts say to each other. The mover needs all four ranks for
# that. ds41-fast has its own collectives here, and `hooks.hpp` answers for the hosts.
set -e
here=$(cd "$(dirname "$0")" && pwd); built=$1; obj=$2; packs=$3; traced=$4; out=$5
[ -f "$out/ring_cpp.txt" ] || "$here/run.sh" "$built" "$obj" "$packs/rank0.ds41" "$out/ring_cpp.txt" "$built/original"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for rank in 0 1 2 3; do
    RANK=$rank TRACE_RING=$work SET="RING_SEA=$work/sea RING_RANK=$rank" "$here/run.sh" "$built" "$obj" \
        "$packs/rank$rank.ds41" "$work/trace.$rank" "$traced" > "$work/said.$rank" 2>&1 &
done
wait
tail -n 3 "$work"/said.*
cp "$work/trace.0" "$out/ring_rust.txt"
python3 "$here/compare.py" "$out/ring_cpp.txt" "$out/ring_rust.txt" --more real "${@:6}"
