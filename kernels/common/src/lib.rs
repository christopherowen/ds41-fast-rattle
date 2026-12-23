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

/// For the `DisjointSlice`s of a kernel with `domain = 2`: `DisjointSlice<f32, Grid>`. Without it the kernel compiles,
/// but the mover can't launch it, since the index of a thread in a row of blocks isn't one in a grid.
pub type Grid = cuda_device::thread::Index2D<1>;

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
