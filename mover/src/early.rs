//! Orders that come over the network cards.
//!
//! Rank 0's engine sends each order to the engines of the other ranks over TCP, and they give it to their movers. So
//! these begin later than rank 0's mover, which then waits for them in its first sum. If all ranks can send messages
//! (`Start`), rank 0's mover also sends the order on over the cards as soon as it has it, and the others carry out
//! whichever copy comes first. In the C++ (`include/ds41_ctrl_fastpath.hpp`) that is the only copy.
//!
//! The engine's copy still decides. A mover has both before it answers, and they have to be the same words, or it says
//! so and ends. So the engine sees what it would see without the cards: an answer after each order that it gave.
//!
//! An order goes over the cards if all movers get it and it fits into a message. The messages have numbers, so all
//! ranks have to agree on that. It only depends on the order itself and on the kind of the network.

use crate::check;
use crate::error::Result;
use crate::orders::Order;
use crate::pipe::Source;
use crate::ring::Ring;
use std::hint::spin_loop;
use std::time::{Duration, Instant};

/// How long a mover watches the cards after an answer. While a client waits for tokens, the next order comes far
/// sooner. After that it sleeps until its engine has something.
const WATCHED: Duration = Duration::from_millis(2);
/// It looks at the cards so many times before it looks at the pipe and the clock. The pipe takes a system call.
const LOOKS: u32 = 64;
/// How long rank 0's copy may take if the engine's was first.
const PATIENCE: Duration = Duration::from_secs(5);

/// What this rank does with orders over the cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Early {
    /// It is rank 0, which sends them. The others take them.
    pub sends: bool,
    /// The most bytes of one.
    pub most: usize,
}

impl Early {
    /// Whether an order of so many words goes over the cards too. An engine may answer `Map` and `Unmap` itself, and
    /// then its mover never sees them. `Load` comes before there is a ring, and `Stop` ends it.
    pub fn has(self, order: &Order, words: usize) -> bool {
        let to_all = !matches!(order, Order::Load { .. } | Order::Map { .. } | Order::Unmap { .. } | Order::Stop);
        to_all && 8 + 4 * words <= self.most
    }
}

/// Waits a moment for the next order. If it comes over the cards first, then it is in `order`.
pub fn is_first(from: &impl Source, ring: &dyn Ring, order: &mut Vec<u8>) -> Result<bool> {
    let end = Instant::now() + WATCHED;
    loop {
        for _ in 0..LOOKS {
            if ring.hear(order)? {
                return Ok(true);
            }
            spin_loop();
        }
        if from.has_more()? || Instant::now() > end {
            return Ok(false);
        }
    }
}

/// Waits for rank 0's copy of an order that the engine gave first. Rank 0 sent it before its own mover began.
pub fn wait(ring: &dyn Ring, order: &mut Vec<u8>) -> Result<()> {
    let end = Instant::now() + PATIENCE;
    while !ring.hear(order)? {
        check!(Instant::now() <= end, "an order of the engine didn't come over the network cards");
        spin_loop();
    }
    Ok(())
}
