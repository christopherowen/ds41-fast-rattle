#!/bin/bash
# In the container: four.sh PROGRAMS CARDS_RUN FOLDER [TABLES [SPARKNET]] fills the folder for `four.py`: the stand-ins
# for CUDA, whose kernels can really run, and for libibverbs, four packs, and `mover`, `digests` and `ringed` from
# PROGRAMS. CARDS_RUN is what bazel builds from `tests/cards_run`, and TABLES what `engram/tables.sh` makes. `ringed`
# doesn't need these. SPARKNET is the tree of dgx-spark-networking at v0.8.0, for a ring of cables.
set -e
here=$(cd "$(dirname "$0")" && pwd); programs=$1; cards=$2; folder=$3; tables=$4; sparknet=$5
mkdir -p "$folder/pack" "$folder/verbs"
if [ ! -f "$folder/libcuda.so.1" ] || [ -n "$AGAIN" ]; then
    LIVE=1 ONLY_STAND_INS=1 "$here/build.sh" - "$folder" "$folder"
    g++ -std=c++17 -O2 -g -Wall -Wextra -I"$here/verbs" -shared -fPIC -Wl,-soname,libibverbs.so.1 \
        "$here/verbs/standin.cpp" -o "$folder/verbs/libibverbs.so.1" -lpthread
    g++ -std=c++17 -O2 -Wall -Wextra -shared -fPIC "$here/verbs/slow.cpp" -o "$folder/verbs/libslow.so" -ldl
    g++ -std=c++20 -O2 -Wall -Wextra -shared -fPIC "$here/memory.cpp" -o "$folder/libmemory.so" -ldl
fi
if [ -n "$sparknet" ]; then "$here/verbs/sparknet.sh" "$sparknet" "$folder/verbs"; fi
for rank in 0 1 2 3; do
    if [ -n "$TRACE_GATE_WIDTH" ]; then
        python3 "$here/fake_pack.py" "$folder/pack/rank$rank.ds41" $rank --gate-width "$TRACE_GATE_WIDTH" --reuse
    else
        [ -f "$folder/pack/rank$rank.ds41" ] || python3 "$here/fake_pack.py" "$folder/pack/rank$rank.ds41" $rank
    fi
done
printf 'MemTotal: 125513728 kB\nMemFree: 32000000 kB\nMemAvailable: 32000000 kB\n' > "$folder/meminfo"
[ -z "$tables" ] || ln -sfn "$(realpath "$tables")" "$folder/tables"
# What bazel builds is read-only.
cp -f "$programs/mover" "$programs/digests" "$programs/ringed" "$cards" "$folder/"
