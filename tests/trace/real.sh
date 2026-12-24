#!/bin/bash
# In the container: real.sh BUILT OBJ PACKS TRACED OUT compares what the mover and ds41-fast ask of CUDA for the same
# work as each rank, if both have their real ring. BUILT and OBJ are what `build.sh` makes with RING=1, PACKS has
# `rank0.ds41` to `rank3.ds41`, and TRACED is the mover's program. OUT gets the traces `ring_cpp.0.txt` to
# `ring_cpp.3.txt`, and `ring_rust.0.txt` and so on.
#
# No kernel runs, so nothing goes over the ring but what the hosts say to each other. The mover needs all four ranks for
# that. ds41-fast has its own collectives here, and `hooks.hpp` answers for the hosts.
set -e
here=$(cd "$(dirname "$0")" && pwd); built=$1; obj=$2; packs=$3; traced=$4; out=$5
ranks() { python3 "$here/ranks.py" "$@"; }
if [ ! -f "$out/ring_cpp.3.txt" ]; then
    ranks "$here/run.sh" "$built" "$obj" "$packs/rank{rank}.ds41" "$out/ring_cpp.{rank}.txt" "$built/original"
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ranks env TRACE_RING="$work" "SET=RING_SEA=$work/sea RING_RANK={rank}" "$here/run.sh" "$built" "$obj" \
    "$packs/rank{rank}.ds41" "$out/ring_rust.{rank}.txt" "$traced"
python3 "$here/compare.py" "$out/ring_cpp.{rank}.txt" "$out/ring_rust.{rank}.txt" --more real "${@:6}"
