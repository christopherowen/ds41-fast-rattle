//! The graphs of decode passes. `DecodeGraphCache`.

use crate::device::{Graph, Stream};
use crate::error::Result;
use crate::pass::{Alike, Drafts};
use std::collections::HashMap;

/// How many graphs are kept. `kDefaultMaxEntries`.
const MOST: usize = 192;
/// How often a width that few passes have runs without a graph. `kNonCanonicalWarmupHits`.
const RARE: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// The first layer in the graph.
    pub first: usize,
    pub alike: Alike,
    /// What the Engram makes in it.
    pub engram: u8,
    /// Whether it ends with the choice of the tokens, if it has the last layer.
    pub chooses: bool,
}

struct Kept {
    graph: Graph,
    used: u64,
}

#[derive(Default)]
pub struct Graphs {
    kept: HashMap<Key, Kept>,
    /// How often a rare one ran without a graph.
    seen: HashMap<Key, u32>,
    runs: u64,
}

impl Graphs {
    /// Runs what `give` puts on a stream, and that is always the same for a key. If there is a graph of it, `give`
    /// isn't called. `exec_decode_segment`.
    ///
    /// What it changes of the mover's own state has to be as before when it ends, since a graph doesn't change that.
    pub fn run(&mut self, stream: &Stream, key: Key, give: impl FnOnce() -> Result<()>) -> Result<()> {
        self.runs += 1;
        if let Some(kept) = self.kept.get_mut(&key) {
            kept.used = self.runs;
            return stream.run(&kept.graph);
        }
        if !is_usual(&key) {
            let seen = self.seen.entry(key).or_default();
            if *seen < RARE {
                *seen += 1;
                return give();
            }
        }
        // If there is no graph, the original goes on without one on this rank alone. Here the mover stops.
        let graph = stream.capture(give)?;
        if self.kept.len() >= MOST {
            let oldest = self.kept.iter().min_by_key(|(key, kept)| (is_usual(key), kept.used)).map(|(key, _)| *key);
            oldest.map(|key| self.kept.remove(&key));
        }
        let kept = self.kept.entry(key).insert_entry(Kept { graph, used: self.runs });
        stream.run(&kept.get().graph)
    }
}

/// Whether many passes have such a width. `is_canonical_decode_bucket` and `hot_bucket`.
fn is_usual(key: &Key) -> bool {
    match key.alike.rows {
        ..=8 | 12 | 16 | 20 | 24 | 28 | 32 | 36 | 40 | 48 | 56 | 64 | 80 | 96 | 128 | 160 | 192 => true,
        9..=48 => key.alike.drafts != Drafts::No,
        _ => false,
    }
}
