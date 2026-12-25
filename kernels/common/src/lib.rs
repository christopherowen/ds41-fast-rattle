//! What the kernels share. The macros are for code with branches, because Lean follows no call that is left in a kernel.
#![no_std]

use cuda_core::DeviceCopy;
use cuda_device::grid::dependency;

/// A row of the model.
pub const HIDDEN: usize = 5120;

/// What shared memory has to start at a multiple of, if a kernel copies boxes of a tensor map there: 1024 for boxes whose
/// rows have 128 bytes, 512 with 64 bytes, and 256 with 32. Below that, the bits of an address decide where a piece of 16
/// bytes of a box goes, and the kernels load from there. This is the largest of the three, for all of them. ptxas starts
/// shared memory at 1024 also where less is declared, but promises it nowhere.
pub const BOXES: usize = 1024;

/// Four words that the GPU loads and stores at once, which it does only for elements aligned to 16 bytes.
/// Lean takes a kernel that copies or writes a whole one. One that reads a field looks to it like a cast, so
/// the kernels that do take `u128`.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Quad(pub u32, pub u32, pub u32, pub u32);

/// Zero.
pub const NOTHING: Quad = Quad(0, 0, 0, 0);

/// For the `DisjointSlice`s of a kernel with `domain = 2`: `DisjointSlice<f32, Grid>`. Without it the kernel compiles,
/// but the mover can't launch it, since the index of a thread in a row of blocks isn't one in a grid.
pub type Grid = cuda_device::thread::Index2D<1>;

/// Whether a row can have these six experts. The router leaves six different ones, in order. The kernels that add up what
/// a row's experts make wait for the turn of each, so with others they would wait for good.
#[inline(always)]
pub fn are_experts(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> bool {
    (a < b) & (b < c) & (c < d) & (d < e) & (e < f) & (f < 384)
}

/// One over a ue8m0 scale. 254 and 255 both give the least normal value, as `dev_ue8m0_inv_to_f32` does.
#[inline(always)]
pub fn inverse(scale: u32) -> f32 {
    f32::from_bits((if scale >= 254 { 1 } else { 254 - scale }) << 23)
}

/// For a kernel that is launched while the one before still runs: waits until that has ended and all that it wrote can be
/// seen. A function that is safe to call, for kernels with `verify`, which allow no `unsafe`.
#[inline(always)]
pub fn wait_for_the_kernel_before() {
    // SAFETY: it touches no memory, and returns at once if nothing is left to wait for.
    unsafe { dependency::wait() }
}

/// Lets the next kernel start, if it was launched that way, although this one still runs. Lean doesn't see that the next one
/// has to call `wait_for_the_kernel_before` before it reads what this one writes. `tests/ptx` checks that each port does so
/// where the C++ does.
#[inline(always)]
pub fn let_the_next_kernel_start() {
    // SAFETY: it touches no memory. For the next kernel see above.
    unsafe { dependency::trigger_dependents() }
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

/// The kernels of a crate for the mover: `programs! { linear_small = linear::linear_small, ... }` names each
/// `cuda_module` and makes `Programs`, with a field for each. All of a crate's kernels are in one image, and `load`
/// loads it once. Every `cuda_module` in a list has to be of the crate that calls this.
#[macro_export]
macro_rules! programs {
    ($first:ident = $($first_path:ident)::+ $(, $name:ident = $($path:ident)::+)* $(,)?) => {
        /// This crate's kernels on the GPU.
        pub struct Programs {
            pub $first: $($first_path)::+::LoadedModule,
            $(pub $name: $($path)::+::LoadedModule,)*
        }

        impl Programs {
            pub fn load(
                context: &::std::sync::Arc<::cuda_core::CudaContext>,
            ) -> ::core::result::Result<Self, ::cuda_host::EmbeddedModuleError> {
                // SAFETY: the compiler has put the image of this crate into the program, and the image has the kernels
                // with the arguments that their modules state, since both come from the same source.
                let $first = unsafe { $($first_path)::+::load(context) }?;
                $(
                    // SAFETY: the same image has the kernels of all the crate's modules.
                    let $name = unsafe { $($path)::+::from_module($first.as_cuda_module().clone()) }
                        .map_err(::cuda_host::EmbeddedModuleError::Driver)?;
                )*
                Ok(Self { $first, $($name,)* })
            }
        }
    };
}
