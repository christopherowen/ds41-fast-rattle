//! The body of the drafter.
//!
//! This program only builds the kernels. `tests/ptx/draft_body.py` compares them with those of ds41-fast.

/// An element of a dense tensor, which is either `$wide` or `$narrow`. The other one is empty.
macro_rules! dense {
    ($wide:ident, $narrow:ident, $at:expr) => {{
        let at: usize = $at;
        if $wide.is_empty() { cuda_device::convert::bf16_to_f32($narrow[at]) } else { $wide[at] }
    }};
}

mod taps;

fn main() {}
