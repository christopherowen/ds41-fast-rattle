#!/bin/bash
# arm64.sh PROGRAM OUTPUT: makes a program here into an ARM64 Linux executable that is proved to meet its claim.
#
# PROGRAM is a folder with a `claim`, such as passes. Two folders come from rattle-arm64 (rattle/ports/arm64):
#   RATTLE   Rattle with the compiler that retarget.sh builds, which states its verdicts for ARM64
#   THEORIES what merge.sh writes: the verified backend
# ANTT, ANTT_CORE and JOBS go to its recheck.sh. BAZEL_ROOT is Bazel's output folder.
set -euo pipefail
shopt -s inherit_errexit
here=$(cd "$(dirname "$0")/.." && pwd) program=$1 name=${1##*/} output=$(realpath -m "$2")
rattle=$(realpath "$RATTLE") theories=$(realpath "$THEORIES") work=$here/build/$program
claim=$program/claim/$name
bazel() { command bazel ${BAZEL_ROOT:+--output_user_root="$BAZEL_ROOT"} "$@" --override_module=rattle="$rattle" \
  --incompatible_strict_action_env --symlink_prefix="$here/build/bazel-"; }

rm -f "$output"
cd "$here"
bazel build "//$program"
bin=$(bazel info bazel-bin)

# What each library and then each crate here left, in the order in which they use each other.
caches=("$bin/external/rattle+/bazel/checked_linux_logic")
add() {
  local step
  for step in "${@:2}"; do [ ! -d "$1.$step.cache" ] || caches+=("$1.$step.cache"); done
}
libraries=$(cd "$rattle" && source bootstrap/steps.sh && crates library/std)
for library in $libraries; do
  library=${library%%:*}
  add "$bin/external/rattle+/$library/${library##*/}" contracts theorem
done
# Only the program has a verdict, and only the others a typing of their own. Bazel leaves old outputs where they are, so what
# another program of the same name left there may not get in.
while read -r crate folder; do
  [ ! -d "$rattle/$folder/specs" ] || continue
  folder=$(realpath --relative-to=. "$program/claim/$folder") last=typing
  [ "$folder" != "$program" ] || last=verdict
  add "$bin/$folder/$crate" contracts theorem $last
done < <(tac "$claim.crates")

# Bazel's folders have links, which the recheck refuses.
rm -rf "$work"
mkdir -p "$work/caches"
copies=()
for cache in "${caches[@]}"; do
  copies+=("$work/caches/${#copies[@]}-${cache##*/}")
  cp -rL --no-preserve=mode --reflink=auto "$cache" "${copies[-1]}"
done
RATTLE=$rattle WORK=$work/recheck "$theories/bootstrap/recheck/recheck.sh" "$claim" "$work/program" "${copies[@]}"
tools/nothing_left_out.sh "$work/recheck"
mv "$work/program" "$output"
