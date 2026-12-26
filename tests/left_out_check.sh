#!/bin/bash
# left_out_check.sh PORT THEORIES WORK: shows that `tools/arm64.sh` ends with an error, and without a program, if the ARM64 backend
# left out functions of it, and only then.
#
# PORT is rattle/ports/arm64 of rattle-arm64, with its test program `homes`. THEORIES is what its merge.sh wrote. WORK is a new folder.
# `homes` has locals right at the end of what one instruction reaches. It's made twice: with the backend as it is, and with one that takes
# offsets up to 4,095 times a home's size for in reach, where the instructions' model ends at 2,047. ANTT, ANTT_CORE and JOBS are as in
# `tools/arm64.sh`. It takes less than a minute.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd) port=$(realpath "$1") theories=$(realpath "$2") work=$(realpath -m "$3")
mkdir "$work"
cp -r "$theories" "$work/planted"
words=$work/planted/bootstrap/backend/src/Arm64/Words.antt
right='ltb ((extent - offset) / byte_count w) 2048'
[ "$(grep -cF "$right" "$words")" = 1 ] || { echo "error: $words doesn't have the bound once" >&2; exit 1; }
sed -i "s|$right|${right/2048/4096}|" "$words"

# `tools/arm64.sh` itself, but with stand-ins for Bazel and for the recheck, which leaves the list that `homes` has.
tree=$work/tree fake=$work/fake
mkdir -p "$tree/some/claim" "$fake/bin/external/rattle+/bazel/checked_linux_logic" "$fake/bootstrap/recheck"
cp -r "$here/tools" "$tree"
echo "some .." > "$tree/some/claim/some.crates"
echo 'crates() { :; }' > "$fake/bootstrap/steps.sh"
printf '#!/bin/bash\n[[ " $* " != *" info "* ]] || echo "%s/bin"\n' "$fake" > "$fake/bazel"
printf '#!/bin/bash\nmkdir "$WORK"; echo program > "$2"; [ ! -e "$MADE/stubs" ] || cp "$MADE/stubs" "$WORK"\n' > "$fake/bootstrap/recheck/recheck.sh"
chmod +x "$fake/bazel" "$fake/bootstrap/recheck/recheck.sh"

failed=0
# expect WHAT WANTED FOLDER: whether the build of the program that was made in FOLDER ends well, and with a program.
expect() {
  local got=refused
  echo old > "$work/output"
  ! MADE=$3 PATH=$fake:$PATH RATTLE=$fake THEORIES=$fake "$tree/tools/arm64.sh" some "$work/output" 2> "$work/said" || got=accepted
  [ "$got" = "$2" ] || failed=1
  echo "$1: $got$([ "$got" = "$2" ] || echo ", but it should be $2")"
  sed 's/^/  /' "$work/said"
  [ "$(cat "$work/output" 2> /dev/null)" = "$([ "$2" = refused ] || echo program)" ] || { echo "  and leaves the wrong output"; failed=1; }
}
# The check of `run_programs.sh` may fail, so only what the backend left behind counts.
for backend in "$theories" "$work/planted"; do
  "$port/tests/run_programs.sh" "$backend" "$work/${backend##*/}.made" homes > "$work/${backend##*/}.log" 2>&1 || :
done
expect "the backend as it is" accepted "$work/${theories##*/}.made/homes"
expect "with too large a bound" refused "$work/planted.made/homes"
grep -q function_item "$work/said" || { echo "but not for a function" >&2; failed=1; }
mkdir "$work/empty"
expect "without a list" refused "$work/empty"
exit $failed
