# What `start.sh` and `stop.sh` have in common: the settings, and how to reach the four nodes.

RANKS="0 1 2 3"
SETTINGS="DS41_HOSTS DS41_PEERS DS41_VERBS DS41_SPARKNET_MAP DS41_SPARKNET_LIB_DIR DS41_SPARKNET_PROXY_CPU DS41_SPARKNET_QP_TIMEOUT DS41_ENGINE DS41_MOVER DS41_PICTURES DS41_PACK_DIR DS41_PACK_MANIFEST DS41_TOKENIZER
  DS41_MAX_SLOTS DS41_KV_TOKENS DS41_MAX_MODEL_LEN DS41_PORT DS41_MIN_FREE_MIB DS41_KV_FLOOR_MIB DS41_PIN_CPU
  DS41_PREFIX_CHAIN_MAX DS41_PREFIX_CKPT_HOST_MIB DS41_PREBOOT_COMPACT DS41_RAISE_MEMLOCK DS41_CUDA_LIB_DIR DS41_RUN_DIR
  DS41_HEALTH_TIMEOUT DS41_STOP_TIMEOUT DS41_SSH"

die() { echo "$(basename "$0"): $*" >&2; exit 1; }
# With a full drive the engine must still be stopped. If `/tmp` takes no file, those that this makes, and those of the shell for
# texts like `<<<`, go to the memory disk of Linux.
takes_file() {
  local file full=0
  file="$(mktemp "$1/ds41-room.XXXXXX" 2>/dev/null)" || return 1
  { printf '%65536s' "" >"$file"; } 2>/dev/null || full=1
  rm -f "$file"
  return $full
}
if [[ -z "${TMPDIR:-}" ]] && ! takes_file /tmp && takes_file /dev/shm; then export TMPDIR=/dev/shm; fi

usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }

# Settings in a file are data. Nothing in it is run: no `$`, no backquotes, no globs.
CFG_WORD="('[^']*'|\"[^\"\$\`\\\\]*\"|[A-Za-z0-9_./:,@%+=-]+)+"
CFG_TAIL='([[:space:]]+(#.*)?)?$'
CFG_SCALAR="^(DS41_[A-Z0-9_]+)=(${CFG_WORD})?${CFG_TAIL}"
CFG_ARRAY="^(DS41_[A-Z0-9_]+)=[(]([[:space:]]*${CFG_WORD})*[[:space:]]*[)]${CFG_TAIL}"

# These may be a list. Of any other setting the shell would take the first word, and nobody would notice the rest.
is_list() { [[ "$1" == DS41_HOSTS || "$1" == DS41_SSH ]]; }
is_setting() { case " $(echo $SETTINGS) " in *" $1 "*) return 0 ;; esac; return 1; }

load_config() {
  local file="$1" line n=0 name
  [[ -f "$file" && -r "$file" ]] || die "can't read the settings in $file"
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" =~ $CFG_SCALAR || "$line" =~ $CFG_ARRAY ]]; then
      name="${BASH_REMATCH[1]}"
      is_setting "$name" || die "$file:$n: the port has no setting '$name'"
      [[ "$line" != "$name=("* ]] || is_list "$name" || die "$file:$n: $name takes one value, not a list"
      eval "$line"
    else
      [[ "$line" != *"~"* ]] || die "$file:$n: expected DS41_NAME=value, and a path with a ~ in quotes"
      die "$file:$n: expected DS41_NAME=value or DS41_NAME=(word ...)"
    fi
  done <"$file"
}

# Words of a setting that is an array, or one text with blanks between them.
words_of() {
  local name="$1" kind
  WORDS=()
  kind="$(declare -p "$name" 2>/dev/null || true)"
  case "$kind" in
    "declare -a"*) eval "WORDS=(\${${name}[@]+\"\${${name}[@]}\"})" ;;
    "") ;;
    *) read -r -a WORDS <<<"${!name}" ;;
  esac
}

is_number() { [[ "$1" =~ ^(0|[1-9][0-9]{0,9})$ ]]; }
between() { is_number "${!1}" && ((${!1} >= $2 && ${!1} <= $3)) || die "$1 has to be from $2 to $3, not '${!1}'"; }

find_nodes() {
  local i j
  if ! declare -p DS41_HOSTS >/dev/null 2>&1; then DS41_HOSTS="spark-01 spark-02 spark-03 spark-04"; fi
  if ! declare -p DS41_SSH >/dev/null 2>&1; then DS41_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"; fi
  words_of DS41_HOSTS; HOSTS=(${WORDS[@]+"${WORDS[@]}"})
  words_of DS41_SSH; SSH=(${WORDS[@]+"${WORDS[@]}"})
  [[ ${#SSH[@]} -ge 1 ]] || die "DS41_SSH is empty"
  [[ ${#HOSTS[@]} -eq 4 ]] || die "DS41_HOSTS has to name 4 nodes, not ${#HOSTS[@]}"
  for i in $RANKS; do
    [[ "${HOSTS[$i]}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]] || die "rank $i can't run on '${HOSTS[$i]}'"
    for ((j = 0; j < i; j++)); do
      [[ "${HOSTS[$i]}" != "${HOSTS[$j]}" ]] || die "ranks $j and $i are both on ${HOSTS[$i]}"
    done
  done
  DS41_RUN_DIR="${DS41_RUN_DIR:-~/.cache/ds41-rattle}"
  DS41_STOP_TIMEOUT="${DS41_STOP_TIMEOUT:-10}"
  between DS41_STOP_TIMEOUT 1 3600
}

# Runs a script on a node, with these arguments.
remote() {
  local host="$1" script="$2" quoted=""; shift 2
  [[ $# -eq 0 ]] || quoted="$(printf '%q ' "$@")"
  "${SSH[@]}" "$host" "bash -s -- $quoted" <<<"$script"
}

label() { printf 'rank %d (%s)' "$1" "${HOSTS[$1]}"; }

# Calls a function for all ranks at once. What each prints is in $WORK/FUNCTION.RANK, and its status in STATUS.
STATUS=()
everywhere() {
  local f="$1" rank pids=()
  for rank in $RANKS; do
    "$f" "$rank" >"$WORK/$f.$rank" 2>&1 &
    pids+=($!)
  done
  for rank in $RANKS; do
    if wait "${pids[$rank]}"; then STATUS[$rank]=0; else STATUS[$rank]=$?; fi
  done
}

show() {
  local f="$1" rank="$2" line
  [[ "${STATUS[$rank]}" != 255 ]] || echo "$(label "$rank"): can't be reached" >&2
  while IFS= read -r line; do echo "$(label "$rank"): $line" >&2; done <"$WORK/$f.$rank"
}

# ## On a node
#
# Each rank has one process that watches the others, and a file that names it: its number, when it began, and which start
# it belongs to. A number alone isn't enough, since Linux gives it to another process later.
NODE='
set -u
fail() { echo "FAIL $*"; exit 1; }
expand() { case "$1" in "~/"*) printf "%s\n" "$HOME/${1#\~/}" ;; *) printf "%s\n" "$1" ;; esac; }
RUN_DIR="$(expand "$RUN_DIR_IN")"
FILE="$RUN_DIR/rank$RANK.pid"; LOCK="$RUN_DIR/rank$RANK.lock"; LOG="$RUN_DIR/rank$RANK.log"; OVER="$RUN_DIR/rank$RANK.over"; TAG="ds41-rattle-rank$RANK"
available() { awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo; }
# When the process began, unless it is gone.
began() {
  local text fields
  text="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  text="${text##*) }"
  read -r -a fields <<<"$text"
  [ "${#fields[@]}" -ge 20 ] && [ "${fields[0]}" != Z ] || return 1
  printf "%s\n" "${fields[19]}"
}
# The last lines of the log, for a message in a terminal.
ending() { tail -n 5 "$LOG" 2>/dev/null | tail -c 2048 | tr "\n" "|" | LC_ALL=C tr -cd "\40-\176"; }
is_ours() {
  local start
  start="$(began "$1")" && [ "$start" = "$2" ] && { tr "\0" "\n" <"/proc/$1/cmdline" | grep -Fxq -- "$TAG"; } 2>/dev/null
}
private_dir() {
  [ -e "$RUN_DIR" ] || [ -L "$RUN_DIR" ] || { mkdir -p "$(dirname "$RUN_DIR")" && mkdir -m 700 "$RUN_DIR" 2>/dev/null; } || [ -d "$RUN_DIR" ] || fail "can not make $RUN_DIR"
  [ -d "$RUN_DIR" ] && [ ! -L "$RUN_DIR" ] && [ -O "$RUN_DIR" ] || fail "$RUN_DIR has to be a directory of $(id -un), and no link"
  [ $((8#$(stat -c %a "$RUN_DIR") & 8#077)) -eq 0 ] || fail "only $(id -un) may have access to $RUN_DIR (chmod 700)"
}
lock() {
  [ ! -L "$LOCK" ] || fail "$LOCK is a link"
  exec 9>>"$LOCK" || fail "can not open $LOCK"
  flock -x -w "$1" 9 || fail "somebody else starts or stops this rank now"
}
# STATE is none, running, gone or unclear.
look() {
  PID=""; START=""; NAME=""; STATE=none
  [ -e "$FILE" ] || [ -L "$FILE" ] || return 0
  STATE=unclear
  [ -f "$FILE" ] && [ ! -L "$FILE" ] || return 0
  IFS=" " read -r PID START NAME <"$FILE" || return 0
  [[ "$PID" =~ ^[1-9][0-9]{0,9}$ && "$START" =~ ^[0-9]{1,20}$ && "$NAME" =~ ^[A-Za-z0-9-]+$ ]] || return 0
  if is_ours "$PID" "$START"; then STATE=running; else STATE=gone; fi
}
'
