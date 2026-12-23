//! The dense layers and the mixture of experts.
//!
//! The mover launches them. `tests/ptx/moe.py` compares them with those of ds41-fast.

pub mod linear;

ds41_common::programs! {
    linear_small = linear::linear_small,
    linear_small_bf16 = linear::linear_small_bf16,
    linear_one_warp = linear::linear_one_warp,
}
