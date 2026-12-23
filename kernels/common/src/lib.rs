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

/// Reads an element of a `DisjointSlice` that the kernel also writes, with the check that a slice has.
#[macro_export]
macro_rules! take {
    ($from:ident, $at:expr) => {{
        let at: usize = $at;
        assert!(at < $from.len());
        unsafe { *$from.get_unchecked_mut(at) }
    }};
}

/// `a * b - c * d` as nvcc leaves it to ptxas: two products and a difference, none with a rounding mode, so that ptxas
/// fuses the same two in both kernels. LLVM would fuse the first product with the difference itself.
#[macro_export]
macro_rules! difference {
    ($a:expr, $b:expr, $c:expr, $d:expr) => {{
        let it: f32;
        unsafe {
            cuda_device::ptx_asm!(
                "{ .reg .f32 one, two; mul.f32 one, %1, %2; mul.f32 two, %3, %4; sub.f32 %0, one, two; }",
                out("=f") it, in("f") $a, in("f") $b, in("f") $c, in("f") $d, options(register_only),
            )
        };
        it
    }};
}

/// Writes a block out 2 to 20 times, each with the constant `$k` for its turn. A thread's array stays in registers only
/// if all of its indexes are constants, and LLVM leaves larger loops rolled.
#[macro_export]
macro_rules! repeat {
    (2, $k:ident, $body:block) => { $crate::repeat!(@ [0 1] $k $body) };
    (3, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2] $k $body) };
    (4, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2 3] $k $body) };
    (5, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2 3 4] $k $body) };
    (6, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2 3 4 5] $k $body) };
    (8, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2 3 4 5 6 7] $k $body) };
    (10, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2 3 4 5 6 7 8 9] $k $body) };
    (16, $k:ident, $body:block) => { $crate::repeat!(@ [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] $k $body) };
    (20, $k:ident, $body:block) => {
        $crate::repeat!(@ [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19] $k $body)
    };
    (@ [$($turn:literal)*] $k:ident $body:block) => { $({ const $k: usize = $turn; $body })* };
}
