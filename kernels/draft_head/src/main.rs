//! The heads of the drafter.
//!
//! This program only builds the kernels. `tests/ptx/draft_head.py` compares them with those of ds41-fast.

mod adapter;
mod calibrate;
#[allow(dead_code)]
mod candidates;
mod choose;
mod dense;
mod gather_once;
#[allow(dead_code)]
mod heads;
#[allow(dead_code)]
mod hint;
mod learned;
mod markov;
mod network;
mod noise;
mod reduce;
mod refiner;
mod ring;
mod shortlist;
mod svd;
#[allow(dead_code)]
mod values;
mod weights;

/// Four words as the sixteen bytes that a store takes at once.
#[inline(always)]
pub fn join(words: [u32; 4]) -> u128 {
    words[0] as u128 | (words[1] as u128) << 32 | (words[2] as u128) << 64 | (words[3] as u128) << 96
}

/// `publish_single` (include/ds41_dspark_int8_head.cuh:2633): puts the token of step `$step` into the host's mailbox,
/// with no second and no third one, and then tells how many steps are there. The mailbox has room for 512 tokens three
/// times. A fence and a release to the whole system come before that number, so the host that sees it sees the tokens.
macro_rules! mail {
    ($mail:ident, $published:ident, $step:expr, $token:expr) => {{
        let step: usize = $step;
        if step < 512 && 1024 + step < $mail.len() {
            ds41_common::put!($mail, step, $token);
            ds41_common::put!($mail, 512 + step, -1);
            ds41_common::put!($mail, 1024 + step, -1);
        }
        cuda_device::fence::threadfence_system();
        $published[0].store(step as u32 + 1, cuda_device::atomic::AtomicOrdering::Release);
    }};
}
pub(crate) use mail;

fn main() {}
