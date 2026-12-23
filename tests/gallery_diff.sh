#!/bin/bash
# gallery_diff.sh FRONT PROGRAM SEED SESSIONS: builds tests/gallery_diff.rs with the original's vision_cache.rs, and
# runs it. FRONT is the folder of the original's server, and PROGRAM is bazel-bin/tests/gallery_run/gallery_run.
set -e
here=$(cd "$(dirname "$0")" && pwd); front=$1 program=$2; shift 2
made=$(mktemp -d); trap 'rm -r "$made"' EXIT
cp "$here/gallery_diff.rs" "$front/src/sha256.rs" "$front/src/vision_cache.rs" "$made"
# Its state, so that a look at it changes no times.
cat >> "$made/vision_cache.rs" <<'END'
impl FeatureCache {
    pub fn all(&self) -> Vec<(SourceId, u64, Option<usize>)> {
        let state = self.lock();
        let place = |one: &Entry| one.features.as_ref().map(|features| features.as_ptr() as usize);
        state.entries.iter().map(|(id, one)| (*id, one.used, place(one))).collect()
    }
}
END
rustc --edition 2021 -O -A warnings -o "$made/gallery_diff" "$made/gallery_diff.rs"
"$made/gallery_diff" "$program" "$@"
