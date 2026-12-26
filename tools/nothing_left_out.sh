#!/bin/bash
# nothing_left_out.sh WORK: fails if the ARM64 backend left out a function of the program that recheck.sh just made in WORK.
#
# The backend leaves out what it can't put into valid instructions. The program then reports a stack overflow and ends as soon as it
# calls such a function. The claim allows that, so neither the proof nor the recheck refuses it. WORK/stubs lists these functions, of all
# that the program's `main` can reach.
set -euo pipefail
stubs=$1/stubs
[ -f "$stubs" ] || { echo "error: there is no $stubs, so nothing says whether a function is left out" >&2; exit 1; }
[ ! -s "$stubs" ] || {
  echo "error: the ARM64 backend left out $(grep -c '' "$stubs") functions, which would overflow if they were called:" >&2
  cat "$stubs" >&2
  exit 1
}
