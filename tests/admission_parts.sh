#!/bin/sh
# admission_parts.sh DS41 OUT: copies the parts of the C++ admission that tests/admit_diff.cu runs, as they are.
set -eu
mkdir -p "$2"
sed -n '/^inline bool has_free_slot_locked/,/^}/p; /^inline int32_t alloc_slot_locked/,/^}/p
    /^inline void reserve_active_kv_budget_locked/,/^}/p' "$1/src/engine/10_step_common.cuh" > "$2/functions.inc"
sed -n '/^        auto drop_unsafe_consuming = /,/^        };/p
    /^        auto abandon_resume = /,/^        };/p' "$1/src/engine/14_c_api.cuh" > "$2/fallbacks.inc"
awk '/^        const auto\* pool = engine->use_tp4_runtime/ { on = 1 }
    on { print }
    /^        auto ensure_admission_budget = / { last = 1 }
    last && /^        };/ { exit }' "$1/src/engine/14_c_api.cuh" > "$2/budget.inc"
