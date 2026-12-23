//! In which order the kernels of a collective ask for its parts and read them: the drivers
//! `ring_reducescatter_f32_to_bf16`,
//! `ring_alltoall_bytes`, `ds41_ring_launch_alltoall_bytes` and `allgather_bytes`, which all have the same loops.
//!
//! The kernels themselves are launched by the mover. What a slot takes at most is in `most`.

#![forbid(unsafe_code)]

use crate::rounds::{chunk, may_overlap};

/// What one operation takes at most, for each collective, in bytes of a rank's piece.
pub mod most {
    /// Numbers of a sum that go to all: 12 MiB for each peer.
    pub const SUM: u64 = 12 << 20;
    /// Numbers for the rank that adds them up.
    pub const SCATTER: u64 = 12 << 20;
    pub const GATHER: u64 = 12 << 20;
    /// Four pieces share the room of a slot.
    pub const TO_EACH: u64 = 9 << 20;
}

/// One step of a collective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// Wait for the slot's credit, fill it with this part, and raise its flag.
    Ask { from: u64, len: u64 },
    /// Wait for this part and read it. `lag` operations have been asked for since.
    Read { from: u64, len: u64, lag: u64 },
}

/// The steps for a rank's piece of `items`, each of `bytes`, if an operation takes `most` bytes. Parts are whole items.
///
/// If the parts are long, then the next one is asked for before the last one is read, so that the cards always have
/// work.
pub fn steps(items: u64, bytes: u64, most: u64) -> impl Iterator<Item = Act> {
    let each = most.checked_div(bytes).unwrap_or(0);
    let part = move |nth| if each == 0 { None } else { chunk(items, each, nth) };
    let ahead = items > each && may_overlap(each.saturating_mul(bytes));
    (0..).map_while(move |nth| part(nth).map(|(from, len)| (nth, Act::Ask { from, len }))).flat_map(
        move |(nth, ask)| {
            let read = |nth: u64, lag| part(nth).map(|(from, len)| Act::Read { from, len, lag });
            let before = if ahead && nth > 0 { read(nth - 1, 1) } else { None };
            let now = if !ahead || part(nth + 1).is_none() { read(nth, 0) } else { None };
            [Some(ask), before, now].into_iter().flatten()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rounds::ONE_PHASE;

    fn ask(from: u64, len: u64) -> Act {
        Act::Ask { from, len }
    }

    fn read(from: u64, len: u64, lag: u64) -> Act {
        Act::Read { from, len, lag }
    }

    #[test]
    fn short_parts_wait() {
        assert_eq!(
            steps(5, 1, 2).collect::<Vec<_>>(),
            [ask(0, 2), read(0, 2, 0), ask(2, 2), read(2, 2, 0), ask(4, 1), read(4, 1, 0)]
        );
        assert_eq!(steps(0, 1, 2).count(), 0);
        assert_eq!(steps(5, 9, 2).count(), 0);
    }

    #[test]
    fn long_parts_overlap() {
        let each = ONE_PHASE + 1;
        assert_eq!(
            steps(2 * each + 3, 1, each).collect::<Vec<_>>(),
            [
                ask(0, each),
                ask(each, each),
                read(0, each, 1),
                ask(2 * each, 3),
                read(each, each, 1),
                read(2 * each, 3, 0)
            ]
        );
        assert_eq!(steps(each, 1, each).collect::<Vec<_>>(), [ask(0, each), read(0, each, 0)]);
    }

    /// Whatever the sizes, each part is asked for once, in order, then read once, in order, with the right lag.
    #[test]
    fn every_part_once() {
        for items in (0..4000).chain([1 << 20, (12 << 20) + 1, 100 << 20]) {
            for (bytes, most) in [(1, 7), (4, 4096), (2304, most::TO_EACH), (1, most::GATHER)] {
                let (mut asked, mut seen, mut on_the_way) = (0, 0, std::collections::VecDeque::new());
                for act in steps(items, bytes, most) {
                    match act {
                        Act::Ask { from, len } => {
                            assert!(from == asked && len > 0 && len * bytes <= most);
                            asked += len;
                            on_the_way.push_back((from, len));
                        }
                        Act::Read { from, len, lag } => {
                            assert_eq!(on_the_way.pop_front(), Some((from, len)));
                            assert_eq!(on_the_way.len() as u64, lag);
                            seen += len;
                        }
                    }
                    assert!(on_the_way.len() <= 2);
                }
                assert!(asked == items && seen == items && on_the_way.is_empty());
            }
        }
    }
}
