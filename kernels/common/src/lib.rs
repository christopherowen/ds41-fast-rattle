//! What the kernels share. The macros are for code with branches, because Lean follows no call that is left in a kernel.
#![no_std]

use cuda_core::DeviceCopy;

/// A row of the model.
pub const HIDDEN: usize = 5120;

/// Four words that the GPU loads and stores at once, which it does only for elements aligned to 16 bytes.
/// Lean takes a kernel that copies or writes a whole one. One that reads a field looks to it like a cast, so
/// the kernels that do take `u128`.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Quad(pub u32, pub u32, pub u32, pub u32);

/// Zero.
pub const NOTHING: Quad = Quad(0, 0, 0, 0);

/// One over a ue8m0 scale. 254 and 255 both give the least normal value, as `dev_ue8m0_inv_to_f32` does.
#[inline(always)]
pub fn inverse(scale: u32) -> f32 {
    f32::from_bits((if scale >= 254 { 1 } else { 254 - scale }) << 23)
}

/// Writes an element of a `DisjointSlice` for a kernel that Lean doesn't follow. An index past the end stops the kernel,
/// as it does with a slice. That no two threads write the same element is what `tests/ptx` checks.
#[macro_export]
macro_rules! put {
    ($to:ident, $at:expr, $value:expr) => {{
        let at: usize = $at;
        assert!(at < $to.len());
        unsafe { *$to.get_unchecked_mut(at) = $value }
    }};
}
