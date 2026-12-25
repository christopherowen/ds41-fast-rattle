#!/usr/bin/env bash
# stop.sh: stops the engine on all four Sparks.
#
#   launch/stop.sh [--config FILE] [--only NAME] [--dry-run]
#
# Settings are DS41_RANKS (2 only for --dry-run), DS41_HOSTS, DS41_RUN_DIR, DS41_STOP_TIMEOUT and DS41_SSH.
# Rank 0 gives its clients 5 seconds to finish and then stops all ranks. A rank that still runs after DS41_STOP_TIMEOUT
# seconds is killed. With --only, ranks of any other start stay as they are.
#
# It ends with 0 if nothing is left running. A rank can have ended with an error all the same, and then its line says so.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
. "$HERE/common.sh"

CONFIG="" ONLY="" DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) [[ $# -ge 2 ]] || die "--config needs a file"; CONFIG="$2"; shift 2 ;;
    --only) [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9-]+$ ]] || die "--only needs the name of a start"; ONLY="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) die "there is no option '$1' (see --help)" ;;
  esac
done
[[ -z "$CONFIG" ]] || load_config "$CONFIG"
find_nodes
if [[ "$DRY" == 1 ]]; then
  for rank in $RANKS; do echo "$(label "$rank"): would stop the process that $DS41_RUN_DIR/rank$rank.pid names"; done
  exit 0
fi
require_supported
WORK="$(mktemp -d "${TMPDIR:-/tmp}/ds41-stop.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# The keeper needs a moment more than the time that it gives its two processes.
STOP='RUN_DIR_IN="$1"; RANK="$2"; GRACE="$3"; ONLY="$4"
'"$NODE"'
[ -e "$RUN_DIR" ] || { echo "nothing runs"; exit 0; }
private_dir
lock 10
look
# The last line of the keeper says how the mover and the engine have ended.
how() {
  grep "^keeper: .* the mover ended with " "$LOG" 2>/dev/null | tail -n 1 | grep -q " with 0, the engine with 0\$" ||
    echo ", with an error: see $LOG"
}
[ -z "$ONLY" ] || [ "$STATE" = none ] || [ "$NAME" = "$ONLY" ] || { echo "another start has this rank. It stays"; exit 0; }
case "$STATE" in
  none) echo "nothing runs"; exit 0 ;;
  unclear) fail "$FILE makes no sense. Nothing was stopped" ;;
  gone) rm -f "$FILE"; echo "process $PID had ended already$(how)"; exit 0 ;;
esac
waits() {
  local end=$((SECONDS + $1))
  while is_ours "$PID" "$START"; do [ "$SECONDS" -lt "$end" ] || return 1; sleep 0.2; done
}
# Rank 0 stops the other ranks too. So this one can end just before its signal.
kill -TERM "$PID" 2>/dev/null || ! is_ours "$PID" "$START" || fail "can not signal process $PID"
if ! waits $((GRACE * 2 + 5)); then
  # It has a session of its own, so this reaches all that it has started.
  kill -KILL -- "-$PID" 2>/dev/null
  waits 5 || fail "process $PID does not end"
  echo "process $PID was killed"
else
  echo "process $PID has ended$(how)"
fi
rm -f "$FILE"
'
halt() { remote "${HOSTS[$1]}" "$STOP" "$DS41_RUN_DIR" "$1" "$DS41_STOP_TIMEOUT" "$ONLY"; }

everywhere halt
bad=0
for rank in $RANKS; do
  if [[ "${STATUS[$rank]}" == 0 ]]; then echo "$(label "$rank"): $(tail -n 1 "$WORK/halt.$rank")"; else show halt "$rank"; bad=1; fi
done
[[ "$bad" == 0 ]] || die "not all ranks are stopped"
