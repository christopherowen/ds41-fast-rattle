#!/bin/bash
# In the container: run.sh BUILT OBJ PACK TRACE [PROGRAM] runs the traced original as `scripts/cluster_4x_start.sh`
# of ds41-fast would start it. BUILT is the folder that `build.sh` filled, and OBJ the one with `runtime.o.ptx`. PROGRAM
# may have other arguments than the pack and the trace: run.sh BUILT OBJ PACK TRACE PROGRAM ARGUMENTS... starts it with
# these. With NOTHING=1 it gets none.
built=$1; obj=$2; pack=$3; trace=$4; program=${5:-$built/original}
if [ -n "$TRACE_GATE_WIDTH" ]; then
    python3 "$(dirname "$0")/fake_pack.py" "$pack" "${RANK:-0}" --gate-width "$TRACE_GATE_WIDTH" --reuse || exit 1
fi
if [ $# -gt 5 ]; then arguments=("${@:6}"); else arguments=("$pack" "$trace"); fi
if [ -n "$NOTHING" ]; then arguments=(); fi
[ -f "$pack" ] || python3 "$(dirname "$0")/fake_pack.py" "$pack" "${RANK:-0}"
# What a Spark has left when the weights are loaded and the cache for Engram is full. Before that ROOM_MIB more is free.
meminfo=$(mktemp "$built/meminfo.XXXXXX")
cat > "$meminfo" <<END
MemTotal:       125513728 kB
MemFree:        ${AVAILABLE_KB:-32000000} kB
MemAvailable:   ${AVAILABLE_KB:-32000000} kB
END
# In one step, since others may read it now.
chmod 644 "$meminfo"; mv -f "$meminfo" "$built/meminfo"
[ -f "$obj/mesh.o.ptx" ] && mesh=":$obj/mesh.o.ptx"
[ -f "$obj/kinds.o.ptx" ] && kinds=":$obj/kinds.o.ptx"
exec env -i PATH="$PATH" LD_LIBRARY_PATH="$built" TRACE_MEMINFO="$built/meminfo" TRACE_FAIL="$TRACE_FAIL" \
  TRACE_OUT="$TRACE_OUT" \
  TRACE_PTX="$obj/runtime.o.ptx:$obj/vision.o.ptx:$built/original.o.ptx$mesh$kinds" \
  TRACE_RING="$TRACE_RING" DS41_SKIP_BOOT_SHA256=1 \
  DS41_RANK="${RANK:-0}" DS41_WORLD_SIZE=4 DS41_MAX_SLOTS=64 DS41_KV_TOKENS=20971520 DS41_MAX_MODEL_LEN=1048576 \
  DS41_MIN_FREE_MIB=3072 DS41_VISION=1 DS41_BATCH_INVARIANT_EXACT=1 DS41_CDFP16_RS=0 DS41_W2_DIRECT_MR_CDFP16=0 \
  DS41_ENGRAM_CACHE_MIB=8192 DS41_SPEC_K=5 DS41_SPEC_MEM=0 DS41_KV_VMM=1 DS41_CONC_UNIFY=1 \
  DS41_PREFILL_SLICE_ADAPTIVE=1 DS41_C1_TREE_COST_V2=1 DS41_C1_DUAL_CONF_CUTOFF=1 DS41_GRAPH_NODE_PRIO=0 \
  LD_PRELOAD="$built/libmemory.so" TRACE_ROOM="${ROOM_MIB:-86016}" TRACE_CLOCK=1 \
  DS41_KV_PACKED_ONLY=1 DS41_ENGRAM_SAFETY_FLOOR_MIB=4096 $SET "$program" "${arguments[@]}"
