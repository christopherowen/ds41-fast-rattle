//! The host's mailbox, from which the CPU reads the draft as it grows.

use crate::ring::Word;
use cuda_device::atomic::{AtomicOrdering::Release, SystemAtomicU32};
use cuda_device::fence;

/// How many tokens a mailbox has room for.
const MAIL: usize = 512;

/// `DsparkStreamMailbox` (include/ds41_engram_draft_prefetch.hpp:179). The CPU writes to it too, so that all of it is
/// cells and atomics.
#[repr(C, align(64))]
pub struct Mailbox {
    pub generation: Word<u64>,
    pub drafts: Word<i32>,
    pub depths: Word<i32>,
    /// How many tokens there are.
    pub steps: SystemAtomicU32,
    pub space: [Word<u32>; 11],
    /// The token of each step, and the second and the third one that it could be, or -1.
    pub tokens: [Word<i32>; MAIL],
    pub seconds: [Word<i32>; MAIL],
    pub thirds: [Word<i32>; MAIL],
}

const _: () = assert!(size_of::<Mailbox>() == 64 + 3 * 4 * MAIL);

impl Mailbox {
    /// `publish_single` (include/ds41_dspark_int8_head.cuh:2633): puts the token of a step here, with no second and no
    /// third one, and then tells how many steps there are.
    #[inline(always)]
    pub fn publish(&self, step: usize, token: i32) {
        if step < MAIL {
            self.tokens[step].set(token);
            self.seconds[step].set(-1);
            self.thirds[step].set(-1);
        }
        self.tell(step);
    }

    /// Tells the CPU that the step is there. A fence and a release to the whole system come before the number, so that
    /// who sees it sees the tokens.
    #[inline(always)]
    pub fn tell(&self, step: usize) {
        fence::threadfence_system();
        self.steps.store(step as u32 + 1, Release);
    }
}
