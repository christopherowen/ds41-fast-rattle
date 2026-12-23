#!/bin/sh
# begin_parts.sh DS41 OUT: copies the parts of the C++ that choose what a prompt begins with, as they are, for
# tests/begin_diff.cpp.
set -eu
mkdir -p "$2"
sed -n '/^inline ds41::prefix_resume::DispatchThresholds prefix_dispatch_thresholds/,/^}/p
    /^inline bool prefix_inflight_active/,/^}/p
    /^inline std::vector<ds41::prefix_resume::LiveDonor> live_prefix_donors_locked/,/^}/p
    /^inline bool donor_history_matches_locked/,/^}/p' "$1/src/engine/10_step_common.cuh" > "$2/begin_functions.inc"
awk '/^        \/\/ Checkpoint exactness gate / { on = 1 }
    on { print }
    /^        auto abandon_resume = / { last = 1 }
    last && /^        };/ { exit }' "$1/src/engine/14_c_api.cuh" > "$2/begin_choice.inc"
