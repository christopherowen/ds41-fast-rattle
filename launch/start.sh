#!/usr/bin/env bash
# start.sh: starts the engine on four Sparks, and waits until it answers.
#
#   launch/start.sh [--config FILE] [--port PORT] [--max-slots N] [--tokenizer FILE] [--check-packs] [--dry-run]
#
# --check-packs asks Python 3 on each node to compare the local pack table with the common manifest.
#
# Settings come from FILE or from the environment, and have the names of ds41-fast's launcher. So its cluster.conf works
# here, but for DS41_ENV and what the port doesn't have: a setting that isn't known is an error. Quote paths with a `~`.
#
#   DS41_HOSTS           four SSH targets, rank 0 first          ("spark-01 spark-02 spark-03 spark-04")
#   DS41_PEERS           their IPv4:port, in the same order. Only rank 0's is used: the others connect to it
#   DS41_VERBS           both network cards, with the same index (rocep1s0f0:3,roceP2p1s0f0:3)
#   DS41_SPARKNET_MAP    if cables connect the Sparks in a ring, without a switch: the file on each node that says which
#                        card leads where. Then DS41_VERBS isn't used, and DS41_PEERS has to be on another network, since
#                        rank 2 has no cable to rank 0          (none)
#   DS41_SPARKNET_LIB_DIR       where libsparknet_roce.so is     (~/ds41-run)
#   DS41_SPARKNET_PROXY_CPU     the CPU of that library's thread (fast)
#   DS41_SPARKNET_QP_TIMEOUT    how long a card waits, 2^n       (14)
#   DS41_ENGINE          the engine on each node                 (~/ds41-run/engine)
#   DS41_MOVER           the mover on each node                  (~/ds41-run/mover)
#   DS41_PICTURES        reads images for rank 0. Only a pack with the image model needs it    (~/ds41-run/pictures)
#   DS41_PACK_DIR        has rank0.ds41 to rank3.ds41            (~/models/ds41-pack-tp4)
#   DS41_PACK_MANIFEST   what the packs were made of             (DS41_PACK_DIR/pack_manifest.json)
#   DS41_TOKENIZER                                               (DS41_PACK_DIR/tokenizer.json)
#   DS41_MAX_SLOTS       requests at a time, 1 to 64             (64)
#   DS41_KV_TOKENS       tokens that all together may have       (20971520)
#   DS41_MAX_MODEL_LEN   tokens that one text may have           (1048576)
#   DS41_PORT            rank 0 serves HTTP here, on 127.0.0.1   (8199)
#   DS41_MIN_FREE_MIB    a rank ends when less memory is free    (3072)
#   DS41_KV_FLOOR_MIB    no memory for tokens if less was free   (4096)
#   DS41_PIN_CPU         the CPU of the mover's thread, or none  (5, a fast one, as in ds41-fast)
#   DS41_PREFIX_CHAIN_MAX       parked slots of a conversation   (4)
#   DS41_PREFIX_CKPT_HOST_MIB   memory for all checkpoints       (256)
#   DS41_PREBOOT_COMPACT        gives caches back before (0, 1)  (1, needs sudo without a password, else it is skipped)
#   DS41_RAISE_MEMLOCK   if a node lets a session lock little memory, each rank gets more for itself alone, with
#                        `sudo -n prlimit` (0, 1). Nothing on the node changes for good      (0; 1 needs sudo without a password)
#   DS41_CUDA_LIB_DIR    where CUDA's libraries are              (/usr/local/cuda/lib64)
#   DS41_RUN_DIR         logs and pid files                      (~/.cache/ds41-rattle)
#   DS41_HEALTH_TIMEOUT  seconds until it has to answer          (900)
#   DS41_STOP_TIMEOUT    seconds until a rank is killed          (10)
#   DS41_SSH                                                     (ssh -o BatchMode=yes -o ConnectTimeout=10)

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
. "$HERE/common.sh"

CONFIG="" CHECK_PACKS=0 DRY=0 PORT="" SLOTS="" TOKENS_OF=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config | --port | --max-slots | --tokenizer) [[ $# -ge 2 && -n "$2" ]] || die "$1 needs a value" ;;
  esac
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-slots) SLOTS="$2"; shift 2 ;;
    --tokenizer) TOKENS_OF="$2"; shift 2 ;;
    --check-packs) CHECK_PACKS=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) die "there is no option '$1' (see --help)" ;;
  esac
done
[[ -z "$CONFIG" ]] || load_config "$CONFIG"

DS41_PEERS="${DS41_PEERS:-198.51.100.11:29610,198.51.100.12:29610,198.51.100.13:29610,198.51.100.14:29610}"
DS41_VERBS="${DS41_VERBS:-rocep1s0f0:3,roceP2p1s0f0:3}"
DS41_SPARKNET_MAP="${DS41_SPARKNET_MAP:-none}"
DS41_SPARKNET_LIB_DIR="${DS41_SPARKNET_LIB_DIR:-~/ds41-run}"
DS41_SPARKNET_PROXY_CPU="${DS41_SPARKNET_PROXY_CPU:-fast}"
DS41_SPARKNET_QP_TIMEOUT="${DS41_SPARKNET_QP_TIMEOUT:-14}"
DS41_ENGINE="${DS41_ENGINE:-~/ds41-run/engine}"
DS41_MOVER="${DS41_MOVER:-~/ds41-run/mover}"
DS41_PICTURES="${DS41_PICTURES:-~/ds41-run/pictures}"
DS41_PACK_DIR="${DS41_PACK_DIR:-~/models/ds41-pack-tp4}"
DS41_PACK_MANIFEST="${DS41_PACK_MANIFEST:-$DS41_PACK_DIR/pack_manifest.json}"
DS41_TOKENIZER="${TOKENS_OF:-${DS41_TOKENIZER:-$DS41_PACK_DIR/tokenizer.json}}"
DS41_MAX_SLOTS="${SLOTS:-${DS41_MAX_SLOTS:-64}}"
DS41_KV_TOKENS="${DS41_KV_TOKENS:-20971520}"
DS41_MAX_MODEL_LEN="${DS41_MAX_MODEL_LEN:-1048576}"
DS41_PORT="${PORT:-${DS41_PORT:-8199}}"
DS41_MIN_FREE_MIB="${DS41_MIN_FREE_MIB:-3072}"
DS41_KV_FLOOR_MIB="${DS41_KV_FLOOR_MIB:-4096}"
DS41_PIN_CPU="${DS41_PIN_CPU:-5}"
DS41_PREFIX_CHAIN_MAX="${DS41_PREFIX_CHAIN_MAX:-4}"
DS41_PREFIX_CKPT_HOST_MIB="${DS41_PREFIX_CKPT_HOST_MIB:-256}"
DS41_PREBOOT_COMPACT="${DS41_PREBOOT_COMPACT:-1}"
DS41_RAISE_MEMLOCK="${DS41_RAISE_MEMLOCK:-0}"
DS41_CUDA_LIB_DIR="${DS41_CUDA_LIB_DIR:-/usr/local/cuda/lib64}"
DS41_HEALTH_TIMEOUT="${DS41_HEALTH_TIMEOUT:-900}"

find_nodes
between DS41_MAX_SLOTS 1 64
between DS41_KV_TOKENS 1024 33554432
between DS41_MAX_MODEL_LEN 1024 1048576
((DS41_MAX_MODEL_LEN <= DS41_KV_TOKENS)) || die "DS41_MAX_MODEL_LEN is more than DS41_KV_TOKENS"
between DS41_PORT 1 65535
between DS41_MIN_FREE_MIB 3072 4194304
between DS41_KV_FLOOR_MIB 3072 4194304
((DS41_MIN_FREE_MIB <= DS41_KV_FLOOR_MIB)) || die "DS41_MIN_FREE_MIB is more than DS41_KV_FLOOR_MIB"
[[ "$DS41_PIN_CPU" == none ]] || between DS41_PIN_CPU 0 1023
between DS41_PREFIX_CHAIN_MAX 0 4294967295
between DS41_PREFIX_CKPT_HOST_MIB 0 4294967295
between DS41_PREBOOT_COMPACT 0 1
between DS41_RAISE_MEMLOCK 0 1
between DS41_HEALTH_TIMEOUT 1 86400
between DS41_SPARKNET_QP_TIMEOUT 1 31
((DS41_SPARKNET_QP_TIMEOUT >= 14)) || echo "$(basename "$0"): with DS41_SPARKNET_QP_TIMEOUT=$DS41_SPARKNET_QP_TIMEOUT a short pause of the network can stop the engine. The default is 14" >&2
[[ "$DS41_SPARKNET_PROXY_CPU" =~ ^[A-Za-z0-9,-]+$ ]] || die "DS41_SPARKNET_PROXY_CPU has to be a word like fast, or a CPU"
[[ "$DS41_SPARKNET_MAP" == none || "$DS41_SPARKNET_MAP" == /* || "$DS41_SPARKNET_MAP" == "~/"* ]] || die "DS41_SPARKNET_MAP has to be a whole path"
for name in DS41_SPARKNET_MAP DS41_SPARKNET_LIB_DIR DS41_ENGINE DS41_MOVER DS41_PICTURES DS41_PACK_DIR DS41_PACK_MANIFEST DS41_TOKENIZER DS41_CUDA_LIB_DIR DS41_RUN_DIR; do
  [[ "${!name}" != *$'\n'* ]] || die "$name has more than one line"
done

IFS=',' read -r -a PEERS <<<"$DS41_PEERS"
[[ ${#PEERS[@]} -eq 4 ]] || die "DS41_PEERS has to have 4 addresses, not ${#PEERS[@]}"
for peer in "${PEERS[@]}"; do
  [[ "$peer" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}:[1-9][0-9]{0,4}$ ]] || die "'$peer' in DS41_PEERS isn't an address like 10.0.0.1:29610"
done
LEADER="${PEERS[0]}"
[[ "$DS41_VERBS" =~ ^([A-Za-z0-9_]+):([0-9]{1,3}),([A-Za-z0-9_]+):([0-9]{1,3})$ ]] || die "DS41_VERBS has to be like rocep1s0f0:3,roceP2p1s0f0:3"
CARD="${BASH_REMATCH[1]}" OTHER_CARD="${BASH_REMATCH[3]}" GID="${BASH_REMATCH[2]}"
# The mover uses one index for both cards.
[[ "$GID" == "${BASH_REMATCH[4]}" ]] || die "both cards in DS41_VERBS need the same index"

# The same for all ranks, but for --rank, --sees, --build, --weights and --table. Each node finds these out itself, and the ranks
# compare them when they meet.
# One number for this start: no rank of another one gets in.
JOB="$(od -An -N8 -tu8 /dev/urandom | tr -d ' \n')"
[[ "$JOB" =~ ^[0-9]{1,20}$ ]] || die "there is no random number"
SAME=(--job "$JOB" --leader "$LEADER" --card "$CARD" --other-card "$OTHER_CARD" --gid "$GID" --cpu "$DS41_PIN_CPU"
  --port "$DS41_PORT" --slots "$DS41_MAX_SLOTS" --kv-tokens "$DS41_KV_TOKENS" --max-model-len "$DS41_MAX_MODEL_LEN"
  --floor-mib "$DS41_KV_FLOOR_MIB" --chain "$DS41_PREFIX_CHAIN_MAX" --checkpoints-mib "$DS41_PREFIX_CKPT_HOST_MIB")

WAY="through a switch"
[[ "$DS41_SPARKNET_MAP" == none ]] || WAY="by cables in a ring"
echo "$WAY, slots $DS41_MAX_SLOTS, tokens $DS41_KV_TOKENS, up to $DS41_MAX_MODEL_LEN in a text, http://127.0.0.1:$DS41_PORT on ${HOSTS[0]}"
if [[ "$DRY" == 1 ]]; then
  if [[ "$CHECK_PACKS" == 1 ]]; then echo "each rank would check its pack table against $DS41_PACK_MANIFEST"; fi
  echo "nothing is started. Each rank would run:"
  for rank in $RANKS; do
    echo "$(label "$rank"): $DS41_ENGINE --rank $rank --pack $DS41_PACK_DIR/rank$rank.ds41 --tokenizer $DS41_TOKENIZER --map $DS41_SPARKNET_MAP" \
      "--build (of both programs) --weights (of $DS41_PACK_MANIFEST) --table (of engram_hash_meta_1214.bin)" \
      "--sees (1 on rank 0 if its pack has the image model, and else 0) ${SAME[*]}"
  done
  exit 0
fi
for peer in "${PEERS[@]}"; do
  case "$peer" in 192.0.2.* | 198.51.100.* | 203.0.113.*) die "DS41_PEERS still has the example's address $peer" ;; esac
done
# Send the checker with the script. The nodes need only Python and the packs.
PACK_CHECK=""
if [[ "$CHECK_PACKS" == 1 ]]; then
  code="$(cat "$HERE/check_pack.py")"
  [[ -n "$code" ]] || die "empty pack checker"
  printf -v PACK_CHECK 'python3 -IBS -c %q "$MANIFEST" "$PACKS/rank$RANK.ds41" "$RANK" %d || fail "cannot verify the pack of rank $RANK"' "$code" "${#HOSTS[@]}"
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/ds41-start.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# ## Before the start
#
# Only rank 0 reads images, and only if its pack has the image model. The names of all tensors come first in a pack.
SEES='
sees() { [ "$1" = 0 ] && head -c 16777216 "$2" | grep -qaF vision.norm.weight; }
'

# The network cards need memory that stays where it is, and Linux lets a session lock 8 MiB if nobody has set more. Each
# rank has a session of SSH of its own, so it doesn't help to raise the limit in the shell that runs this. A rank without
# it would only fail after it has loaded its weights.
MEMLOCK='
may_lock() {
  local why="DS41_RAISE_MEMLOCK=1 lets each rank raise that for itself alone, if sudo needs no password"
  [ "$(ulimit -l)" != unlimited ] || return 0
  ! ulimit -l unlimited 2>/dev/null || return 0
  [ "$1" != 1 ] || why="sudo -n prlimit did not raise it: $(sudo -n prlimit --memlock=unlimited:unlimited --pid $$ 2>&1 </dev/null)"
  [ "$(ulimit -l)" = unlimited ] || fail "a session of $(id -un) may lock only $(ulimit -l) KiB of memory here, and the network cards need more (ulimit -l). $why"
}
'

CHECK='RUN_DIR_IN="$1"; RANK="$2"; ENGINE="$3"; MOVER="$4"; PACKS="$5"; MANIFEST="$6"; TOKENIZER="$7"; LEAST="$8"; COMPACT="$9"; MAP="${10}"; LIBRARY="${11}"; RAISE="${12}"; PICTURES="${13}"
'"$NODE$MEMLOCK$SEES"'
ENGINE="$(expand "$ENGINE")"; MOVER="$(expand "$MOVER")"; PACKS="$(expand "$PACKS")"; MANIFEST="$(expand "$MANIFEST")"; TOKENIZER="$(expand "$TOKENIZER")"
MAP="$(expand "$MAP")"; LIBRARY="$(expand "$LIBRARY")"
for tool in sha256sum setsid flock mkfifo; do command -v $tool >/dev/null || fail "$tool is missing"; done
[ "$RANK" != 0 ] || command -v curl >/dev/null || fail "curl is missing"
for file in "$ENGINE" "$MOVER"; do [ -f "$file" ] && [ -x "$file" ] || fail "$file is no program"; done
PICTURES="$(expand "$PICTURES")"
TABLE="$PACKS/engram_hash_meta_1214.bin"
for file in "$MANIFEST" "$TOKENIZER" "$TABLE" "$PACKS/rank$RANK.ds41" "$PACKS/engram_L1_rank$RANK.bin" "$PACKS/engram_L14_rank$RANK.bin"; do
  [ -f "$file" ] && [ -r "$file" ] && [ -s "$file" ] || fail "$file is missing or empty"
done
! sees "$RANK" "$PACKS/rank$RANK.ds41" || { [ -f "$PICTURES" ] && [ -x "$PICTURES" ]; } || fail "$PICTURES is no program, and the pack has the image model"
'"$PACK_CHECK"'
if [ "$MAP" != none ]; then
  [ -f "$MAP" ] && [ -r "$MAP" ] && [ -s "$MAP" ] || fail "$MAP is missing or empty"
  [ -f "$LIBRARY/libsparknet_roce.so" ] || fail "$LIBRARY has no libsparknet_roce.so"
fi
private_dir
lock 0
look
case "$STATE" in
  running) fail "this rank runs already, as process $PID. Stop it first" ;;
  unclear) fail "$FILE makes no sense. Look at it, and remove it" ;;
esac
may_lock "$RAISE"
SPACE=off
if [ "$COMPACT" = 1 ]; then
  SPACE=skipped
  sync || true
  if echo 3 2>/dev/null >/proc/sys/vm/drop_caches || echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; then SPACE=caches; fi
  if echo 1 2>/dev/null >/proc/sys/vm/compact_memory || echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null 2>&1; then SPACE=done; fi
fi 2>/dev/null
# All weights go into memory, and the rest of a start takes at least about 3000 MiB. Later the keeper would end the rank.
WEIGHTS=$(($(stat -L -c %s "$PACKS/rank$RANK.ds41") / 1048576)); NEEDED=$((WEIGHTS + 3000 + LEAST))
FREE="$(available)"
[ -n "$FREE" ] && [ "$FREE" -ge "$NEEDED" ] || fail "only ${FREE:-0} MiB of memory are free, and $NEEDED have to be: the weights take $WEIGHTS, the rest of the start 3000, and $LEAST stay free (DS41_MIN_FREE_MIB)"
echo "FREE $FREE MiB, compaction $SPACE"
echo "SUMS $(sha256sum <"$ENGINE" | cut -c1-64) $(sha256sum <"$MOVER" | cut -c1-64) $(sha256sum <"$MANIFEST" | cut -c1-64) $(sha256sum <"$TOKENIZER" | cut -c1-64) $(sha256sum <"$TABLE" | cut -c1-64) $(if [ "$MAP" = none ]; then echo none; else cat "$MAP" "$LIBRARY/libsparknet_roce.so"; fi | sha256sum | cut -c1-64)"
'

# ## The process that has a rank's engine and mover
#
# Two pipes connect them. Nobody else may keep an end of these open: one of the two ends when the other one has, since it
# sees the end of its pipe. If it doesn't within the time, it is killed. The same goes if too little memory is free three
# times in a row: a Spark without any memory left doesn't answer at all any more.
#
# If there is a program that reads images, rank 0's engine has two more pipes to it. It ends when the engine has, and the
# engine goes on without it: then nobody gets an answer about images any more, and everything else stays as it is.
#
# Another pipe is the engine's standard input. When that ends, rank 0 lets its clients finish and then stops all ranks.
# The others pay no attention to it. So it also ends if this process is killed.
KEEPER='MOVER="$1"; LEAST="$2"; GRACE="$3"; RUN_DIR="$4"; OVER="$5"; TABLE="$6"; PACKS="$7"; PICTURES="$8"; shift 8
say() { echo "keeper: $*" >&2; }
# Two descriptors, the first for what goes into the second. The file is gone again before anybody has them.
pipe() {
  local file="$RUN_DIR/pipe.$$" both
  rm -f "$file"
  mkfifo -m 600 "$file" && exec {both}<>"$file" && eval "exec {$1}<\"\$file\" {$2}>\"\$file\"" && exec {both}>&- && rm -f "$file"
}
pipe ORDERS_OUT ORDERS_IN && pipe ANSWERS_OUT ANSWERS_IN && pipe STOP_OUT STOP_IN && pipe FILES_OUT FILES_IN && pipe SEEN_OUT SEEN_IN || { say "no pipes"; exit 1; }
# Whoever writes to one that is gone gets an error, and can say so. Both inherit this.
trap "" PIPE
# This has to come before the two start: a signal can be here before the next line runs. The engine then finds its input ended.
TOLD=0
told() { [ $TOLD = 1 ] || { TOLD=1; exec {STOP_IN}>&-; }; }
trap told TERM INT HUP
# The mover opens the tables of the Engram itself: what they were made with, and the folder with those of its rank. While it
# sorts the memory for the weights, it takes all but a little more than what has to stay free.
DS41_MIN_FREE_MIB="$LEAST" "$MOVER" "$TABLE" "$PACKS" <&$ORDERS_OUT >&$ANSWERS_IN \
  {ORDERS_OUT}<&- {ORDERS_IN}>&- {ANSWERS_OUT}<&- {ANSWERS_IN}>&- {STOP_OUT}<&- {STOP_IN}>&- \
  {FILES_OUT}<&- {FILES_IN}>&- {SEEN_OUT}<&- {SEEN_IN}>&- &
MOVER_PID=$!
PICTURES_PID=
if [ "$PICTURES" != none ]; then
  "$PICTURES" <&$FILES_OUT >&$SEEN_IN \
    {ORDERS_OUT}<&- {ORDERS_IN}>&- {ANSWERS_OUT}<&- {ANSWERS_IN}>&- {STOP_OUT}<&- {STOP_IN}>&- \
    {FILES_OUT}<&- {FILES_IN}>&- {SEEN_OUT}<&- {SEEN_IN}>&- &
  PICTURES_PID=$!
fi
"$@" 3>&$ORDERS_IN 4<&$ANSWERS_OUT 5>&$FILES_IN 6<&$SEEN_OUT <&$STOP_OUT \
  {ORDERS_OUT}<&- {ORDERS_IN}>&- {ANSWERS_OUT}<&- {ANSWERS_IN}>&- {STOP_OUT}<&- {STOP_IN}>&- \
  {FILES_OUT}<&- {FILES_IN}>&- {SEEN_OUT}<&- {SEEN_IN}>&- &
ENGINE_PID=$!
exec {ORDERS_OUT}<&- {ORDERS_IN}>&- {ANSWERS_OUT}<&- {ANSWERS_IN}>&- {STOP_OUT}<&- {FILES_OUT}<&- {FILES_IN}>&- {SEEN_OUT}<&- {SEEN_IN}>&-
runs() { kill -0 "$1" 2>/dev/null; }
# A signal during `wait` can cost the status of a process that ends at that moment, and `wait -n` can lose it altogether. So
# this looks ten times a second whether both still run, and only waits for them when signals are ignored.
LOW=0 LOOKED=-1
while runs $MOVER_PID && runs $ENGINE_PID; do
  sleep 0.1
  if [ $TOLD = 1 ]; then GRACE_END=${GRACE_END:-$((SECONDS + GRACE))}; [ $SECONDS -lt $GRACE_END ] || break; fi
  [ $SECONDS != $LOOKED ] || continue
  LOOKED=$SECONDS
  if [ -n "$PICTURES_PID" ] && ! runs $PICTURES_PID; then
    wait $PICTURES_PID; ENDED=$?; say "$(date -Iseconds) the program that reads images ended with $ENDED. Requests with images get an error now"
    PICTURES_PID=
  fi
  FREE="$(awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo)"
  if [ -n "$FREE" ] && [ "$FREE" -lt "$LEAST" ]; then LOW=$((LOW + 1)); else LOW=0; fi
  if [ $LOW -ge 3 ]; then say "$(date -Iseconds) only $FREE MiB of memory are free, and $LEAST have to be"; break; fi
done
# From here on, the rank has ended, although it takes a moment.
: >"$OVER"
[ $LOW -lt 3 ] || { kill -TERM $ENGINE_PID 2>/dev/null; GRACE=3; }
END=$((SECONDS + GRACE))
left() { for one in $MOVER_PID $ENGINE_PID $PICTURES_PID; do ! runs $one || return 0; done; return 1; }
while left && [ $SECONDS -lt $END ]; do sleep 0.1; done
for one in $MOVER_PID $ENGINE_PID $PICTURES_PID; do if runs $one; then say "process $one is killed"; kill -KILL $one 2>/dev/null; fi; done
trap "" TERM INT HUP
wait $MOVER_PID; MOVER_END=$?
wait $ENGINE_PID; ENGINE_END=$?
say "$(date -Iseconds) the mover ended with $MOVER_END, the engine with $ENGINE_END"
[ $MOVER_END = 0 ] && [ $ENGINE_END = 0 ]
'

LAUNCH='RUN_DIR_IN="$1"; RANK="$2"; OURS="$3"; ENGINE="$4"; MOVER="$5"; PACKS="$6"; MANIFEST="$7"; TOKENIZER="$8"; LEAST="$9"; GRACE="${10}"; CUDA="${11}"; MAP="${12}"; LIBRARY="${13}"; export SPARKNET_ROCE_PROXY_CPU="${14}" SPARKNET_ROCE_QP_TIMEOUT="${15}"; RAISE="${16}" PICTURES="${17}"; shift 17
'"$NODE$MEMLOCK$SEES"'
'"KEEPER=$(printf '%q' "$KEEPER")"'
ENGINE="$(expand "$ENGINE")"; MOVER="$(expand "$MOVER")"; PACKS="$(expand "$PACKS")"; MANIFEST="$(expand "$MANIFEST")"; TOKENIZER="$(expand "$TOKENIZER")"; CUDA="$(expand "$CUDA")"
MAP="$(expand "$MAP")"
[ "$MAP" = none ] || CUDA="$CUDA:$(expand "$LIBRARY")"
# The first 64 bits of a checksum, as a decimal number.
number() { printf "%u\n" "0x$(sha256sum | cut -c1-16)"; }
private_dir
lock 0
look
case "$STATE" in
  running) fail "this rank runs already, as process $PID" ;;
  unclear) fail "$FILE makes no sense. Look at it, and remove it" ;;
esac
may_lock "$RAISE"
BUILD="$(cat "$ENGINE" "$MOVER" | number)"; WEIGHTS="$(number <"$MANIFEST")"; TABLE="$(number <"$PACKS/engram_hash_meta_1214.bin")"
[ ! -s "$LOG" ] || mv -f "$LOG" "$LOG.before"
rm -f "$OVER"
if sees "$RANK" "$PACKS/rank$RANK.ds41"; then SEES=1 PICTURES="$(expand "$PICTURES")"; else SEES=0 PICTURES=none; fi
# With CUDA_LOG_FILE the driver says itself what is wrong. The mover only gets a number.
CUDA_LOG_FILE=stderr LD_LIBRARY_PATH="$CUDA${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" setsid bash -c "$KEEPER" "$TAG" "$MOVER" "$LEAST" "$GRACE" "$RUN_DIR" "$OVER" "$PACKS/engram_hash_meta_1214.bin" "$PACKS" "$PICTURES" \
  "$ENGINE" --rank "$RANK" --sees "$SEES" --pack "$PACKS/rank$RANK.ds41" --tokenizer "$TOKENIZER" --map "$MAP" --build "$BUILD" --weights "$WEIGHTS" --table "$TABLE" "$@" \
  >"$LOG" 2>&1 </dev/null 9>&- &
PID=$!
START="$(began "$PID")" || fail "it ended at once: $(ending)"
# Before anything can wait or fail: without this file `stop.sh` would not find the process.
printf "%s %s %s\n" "$PID" "$START" "$OURS" >"$FILE.new" && mv -f "$FILE.new" "$FILE" || { kill -KILL "$PID" 2>/dev/null; fail "can not write $FILE"; }
for ((i = 0; i < 100; i++)); do
  [ "$(began "$PID")" = "$START" ] || fail "it ended at once: $(ending)"
  ! is_ours "$PID" "$START" || break
  sleep 0.1
done
# If it ends from here on, the check of all ranks says so, with its log.
[ "$i" -lt 100 ] || { kill -KILL "$PID" 2>/dev/null; fail "process $PID did not start"; }
echo "STARTED process $PID, log $LOG"
'

ALIVE='RUN_DIR_IN="$1"; RANK="$2"; WANTED="$3"
'"$NODE"'
look
[ "$STATE" = running ] && [ "$NAME" = "$WANTED" ] && [ ! -e "$OVER" ] || fail "it has ended: $(ending)"
echo "OK $(available) MiB free"
'

READY='curl -s -o /dev/null -w "%{http_code}\n" --max-time "$2" "http://127.0.0.1:$1/health_generate" || echo 000'

NAME="start-$JOB"
check() {
  remote "${HOSTS[$1]}" "$CHECK" "$DS41_RUN_DIR" "$1" "$DS41_ENGINE" "$DS41_MOVER" "$DS41_PACK_DIR" "$DS41_PACK_MANIFEST" \
    "$DS41_TOKENIZER" "$DS41_MIN_FREE_MIB" "$DS41_PREBOOT_COMPACT" "$DS41_SPARKNET_MAP" "$DS41_SPARKNET_LIB_DIR" "$DS41_RAISE_MEMLOCK" "$DS41_PICTURES"
}
launch() {
  remote "${HOSTS[$1]}" "$LAUNCH" "$DS41_RUN_DIR" "$1" "$NAME" "$DS41_ENGINE" "$DS41_MOVER" "$DS41_PACK_DIR" "$DS41_PACK_MANIFEST" \
    "$DS41_TOKENIZER" "$DS41_MIN_FREE_MIB" "$DS41_STOP_TIMEOUT" "$DS41_CUDA_LIB_DIR" \
    "$DS41_SPARKNET_MAP" "$DS41_SPARKNET_LIB_DIR" "$DS41_SPARKNET_PROXY_CPU" "$DS41_SPARKNET_QP_TIMEOUT" "$DS41_RAISE_MEMLOCK" "$DS41_PICTURES" "${SAME[@]}"
}
alive() { remote "${HOSTS[$1]}" "$ALIVE" "$DS41_RUN_DIR" "$1" "$NAME"; }

give_up() {
  trap - INT TERM
  echo "start: $1. What was started is stopped again" >&2
  wait 2>/dev/null || true
  DS41_HOSTS="${HOSTS[*]}" DS41_RUN_DIR="$DS41_RUN_DIR" DS41_STOP_TIMEOUT="$DS41_STOP_TIMEOUT" DS41_SSH="${SSH[*]}" \
    "$HERE/stop.sh" --only "$NAME" >&2 || true
  exit 1
}

everywhere check
bad=0 first=""
for rank in $RANKS; do
  sums="$(sed -n 's/^SUMS //p' "$WORK/check.$rank" | tail -n 1)"
  if [[ "${STATUS[$rank]}" != 0 || ! "$sums" =~ ^([0-9a-f]{64}\ ){5}[0-9a-f]{64}$ ]]; then show check "$rank"; bad=1; continue; fi
  echo "$(label "$rank"): $(sed -n 's/^FREE //p' "$WORK/check.$rank")"
  first="${first:-$sums}"
  if [[ "$sums" != "$first" ]]; then
    echo "$(label "$rank"): the engine, the mover, the manifest, the tokenizer, the Engram's table, or the map of the cables and its library isn't the same as elsewhere" >&2
    printf '  %s\n  %s\n' "$first" "$sums" >&2
    bad=1
  fi
done
[[ "$bad" == 0 ]] || die "nothing was started"

# ## The start

trap 'give_up "it was interrupted"' INT TERM
everywhere launch
for rank in $RANKS; do
  line="$(grep '^STARTED ' "$WORK/launch.$rank" | tail -n 1 || true)"
  if [[ "${STATUS[$rank]}" == 0 && -n "$line" ]]; then echo "$(label "$rank"): ${line#STARTED }"; else show launch "$rank"; bad=1; fi
done
[[ "$bad" == 0 ]] || give_up "a rank didn't start"

all_alive() {
  local rank ok=0
  everywhere alive
  for rank in $RANKS; do
    if [[ "${STATUS[$rank]}" != 0 ]] || ! grep -q '^OK ' "$WORK/alive.$rank"; then show alive "$rank"; ok=1; fi
  done
  return $ok
}
# The engine asks the model for one token then, and says 503 after 10 seconds. So this only ends if a pass takes less than that.
began=$SECONDS end=$((SECONDS + DS41_HEALTH_TIMEOUT)) next=$SECONDS code=""
while ((SECONDS < end)); do
  if ((SECONDS >= next)); then
    all_alive || give_up "a rank has ended"
    next=$((SECONDS + 10))
  fi
  left=$((end - SECONDS)); ((left > 0)) || break
  code="$(remote "${HOSTS[0]}" "$READY" "$DS41_PORT" "$((left < 15 ? left : 15))" 2>/dev/null | tail -n 1)" || code=""
  [[ "$code" != 200 ]] || break
  sleep 2
done
[[ "$code" != 503 ]] || give_up "it runs, but had no token within 10 seconds, for $DS41_HEALTH_TIMEOUT seconds (HTTP 503)"
[[ "$code" == 200 ]] || give_up "it didn't answer within $DS41_HEALTH_TIMEOUT seconds (HTTP ${code:-nothing})"
all_alive || give_up "a rank has ended"
trap - INT TERM
echo "it answers after $((SECONDS - began)) seconds: http://127.0.0.1:$DS41_PORT/v1/chat/completions on ${HOSTS[0]}"
