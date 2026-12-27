//! The graphs of whole drafts. `DsparkFullGraphCacheT` of `include/ds41_decode_graph.hpp`.

use super::batch::Shape;
use super::body::DIRECT;
use crate::device::{Graph, Stream};
use crate::error::Result;
use std::collections::HashMap;

/// How many graphs are kept. `kCompactCapacity`.
const MOST: usize = 128;
/// Batches of up to so many slots come often. `kCompactBatchLimit`.
const USUAL: usize = 16;
/// The time at which a batch of more slots gets its graph. `kNonCanonicalWarmupHits`.
const RARE: u32 = 2;

struct Kept {
    graph: Graph,
    used: u64,
}

#[derive(Default)]
pub struct Graphs {
    kept: HashMap<Shape, Kept>,
    /// How often a batch of many slots came without a graph.
    seen: HashMap<Shape, u32>,
    runs: u64,
    replays: u64,
    captures: u64,
    eager: u64,
}

impl Graphs {
    /// `(cached_entries, replays, captures, eager_runs)`.
    pub fn stats(&self) -> (usize, u64, u64, u64) {
        (self.kept.len(), self.replays, self.captures, self.eager)
    }

    /// Runs what `give` puts on a stream, and that is always the same for a shape. If there is a graph of it, `give`
    /// isn't called.
    ///
    /// What it changes of the mover's own state has to be as before when it ends, since a graph doesn't change that.
    pub fn run(&mut self, stream: &Stream, shape: Shape, give: impl FnOnce() -> Result<()>) -> Result<()> {
        self.runs += 1;
        if crate::decode_timing::eager(stream) {
            self.eager += 1;
            return give();
        }
        if let Some(kept) = self.kept.get_mut(&shape) {
            kept.used = self.runs;
            self.replays += 1;
            return stream.run(&kept.graph);
        }
        // The sums of so many rows aren't made in the ring's memory, and need the host.
        if shape.rows() > DIRECT || !is_due(&mut self.seen, shape) {
            self.eager += 1;
            return give();
        }
        // If there is no graph, the original goes on without one on this rank alone. Here the mover stops.
        let graph = stream.capture(give)?;
        if self.kept.len() >= MOST {
            let oldest = self.kept.iter().min_by_key(|(shape, kept)| (is_usual(shape), kept.used));
            oldest.map(|(shape, _)| *shape).map(|shape| self.kept.remove(&shape));
        }
        self.captures += 1;
        let kept = self.kept.entry(shape).insert_entry(Kept { graph, used: self.runs });
        stream.run(&kept.get().graph)
    }
}

/// `hot_batch`.
fn is_usual(shape: &Shape) -> bool {
    shape.drafts <= USUAL
}

/// Whether a batch without a graph gets one now. `should_capture_on_miss`.
fn is_due(seen: &mut HashMap<Shape, u32>, shape: Shape) -> bool {
    is_usual(&shape) || {
        let seen = seen.entry(shape).or_default();
        *seen += 1;
        *seen >= RARE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_of_many_slots_gets_its_graph_the_second_time() {
        let mut seen = HashMap::new();
        let shape = |drafts, depth| Shape { drafts, depth };
        assert!(is_due(&mut seen, shape(1, 5)) && is_due(&mut seen, shape(16, 5)));
        assert!(!is_due(&mut seen, shape(17, 5)) && !is_due(&mut seen, shape(17, 4)));
        assert!(is_due(&mut seen, shape(17, 5)) && is_due(&mut seen, shape(17, 5)));
        assert!(is_due(&mut seen, shape(17, 4)));
    }
}
