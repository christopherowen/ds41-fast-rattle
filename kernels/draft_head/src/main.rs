//! The heads of the drafter.
//!
//! This program only builds the kernels. `tests/ptx/draft_head.py` compares them with those of ds41-fast.

mod calibrate;
mod choose;
mod heads;
#[allow(dead_code)]
mod hint;
mod learned;
mod noise;

/// Four words as the sixteen bytes that a store takes at once.
#[inline(always)]
pub fn join(words: [u32; 4]) -> u128 {
    words[0] as u128 | (words[1] as u128) << 32 | (words[2] as u128) << 64 | (words[3] as u128) << 96
}

/// `publish_single` (include/ds41_dspark_int8_head.cuh:2633): puts the token of step `$step` into the host's mailbox,
/// with no second and no third one, and then tells how many steps are there. The mailbox has room for 512 tokens three
/// times. The number is released to the whole system, so the host that sees it sees the tokens. The C++ has a fence
/// before the store as well, which adds nothing to it. `$set` is the macro that writes to such a slice.
macro_rules! mail {
    ($set:ident, $mail:ident, $published:ident, $step:expr, $token:expr) => {{
        let step: usize = $step;
        if step < 512 && 1024 + step < $mail.len() {
            $set!($mail, step, $token);
            $set!($mail, 512 + step, -1);
            $set!($mail, 1024 + step, -1);
        }
        $published[0].store(step as u32 + 1, cuda_device::atomic::AtomicOrdering::Release);
    }};
}
pub(crate) use mail;

fn main() {}
