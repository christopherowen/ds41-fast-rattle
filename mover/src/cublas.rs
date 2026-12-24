//! The part of cuBLAS that multiplies the matrices of the image model, loaded by its name. `LazyCublasApi` of
//! `vision/ds41_vision_kernels.cu`. Only rank 0 has that model, so nobody has to choose the same kernels as this does.
//!
//! The library stays loaded, and what it has made stays with it, until the mover ends.

use crate::check;
use crate::cublaslt::Loaded;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::{Read, Write};
use cuda_core::sys::CUstream;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;

// The numbers of `cublas_api.h` and `driver_types.h` that are needed here.
const BF16: c_int = 14;
const AS_IT_IS: c_int = 0;
const TRANSPOSED: c_int = 1;
const COMPUTE_IN_F32: c_int = 68;
/// `CUBLAS_GEMM_DEFAULT_TENSOR_OP`: with the units that are made for products.
const TENSOR_UNITS: c_int = 99;

type Status = c_int;

/// The functions of the library, as `cublas_api.h` declares them. The handle is a pointer to something unknown.
struct Calls {
    start: unsafe extern "C" fn(*mut *mut c_void) -> Status,
    on: unsafe extern "C" fn(*mut c_void, CUstream) -> Status,
    #[allow(clippy::type_complexity)]
    multiply: unsafe extern "C" fn(
        *mut c_void, c_int, c_int, c_int, c_int, c_int, *const f32, *const c_void, c_int, c_int, *const c_void, c_int,
        c_int, *const f32, *mut c_void, c_int, c_int, c_int, c_int,
    ) -> Status,
}

pub struct Library {
    calls: Calls,
    handle: *mut c_void,
}

/// The library, for work on a stream.
#[derive(Clone, Copy)]
pub struct Multiplier<'a> {
    library: &'a Library,
    pub stream: &'a Stream,
}

fn good(status: Status, what: &str) -> Result<()> {
    if status == 0 { Ok(()) } else { Err(Error::new(format!("cuBLAS: {what} ended with status {status}"))) }
}

impl Library {
    /// A context of the GPU has to be bound to the thread, as `Device` leaves it.
    pub fn load() -> Result<Self> {
        let library = Loaded::open(c"libcublas.so.13", "the matrices of the image model")?;
        macro_rules! find {
            ($name:literal) => {{
                let found = library.find($name)?;
                // SAFETY: this is a function, and `Calls` has its type.
                unsafe { std::mem::transmute(found) }
            }};
        }
        let calls = Calls {
            start: find!(c"cublasCreate_v2"),
            on: find!(c"cublasSetStream_v2"),
            multiply: find!(c"cublasGemmEx"),
        };
        let mut handle = null_mut();
        // SAFETY: there is room for the handle.
        good(unsafe { (calls.start)(&mut handle) }, "its start")?;
        check!(!handle.is_null(), "cuBLAS: its start gave nothing");
        Ok(Self { calls, handle })
    }

    pub fn on<'a>(&'a self, stream: &'a Stream) -> Result<Multiplier<'a>> {
        // SAFETY: the stream is of the bound context, and there as long as the answer, which all products need.
        good(unsafe { (self.calls.on)(self.handle, stream.raw()) }, "a stream")?;
        Ok(Multiplier { library: self, stream })
    }
}

impl Multiplier<'_> {
    /// Multiplies rows of `reads` numbers with a matrix that has a row of as many for each number of a result.
    /// `gemm_bf16_rowmajor`.
    pub fn multiply(
        &self, matrix: &Read<'_, u16>, rows: &Read<'_, u16>, to: &mut Write<'_, u16>, reads: usize,
    ) -> Result<()> {
        let (makes, count) = (matrix.len() / reads, rows.len() / reads);
        check!(
            makes > 0 && count > 0 && matrix.len() == makes * reads && rows.len() == count * reads
                && to.len() == count * makes,
            "{} numbers from a matrix of {} and rows of {}, with {reads} in each", to.len(), matrix.len(), rows.len()
        );
        let size = |count: usize| c_int::try_from(count).map_err(|_| Error::new(format!("a product with {count} rows")));
        let (one, zero, at) = (1.0, 0.0, |start: u64| start as usize as *mut c_void);
        let Library { calls, handle } = self.library;
        // SAFETY: all parts are as large as the sizes say, which was checked above. They were borrowed for this stream,
        // and what is written is nowhere else. The factors are read before the call returns, since they are on the host.
        let status = unsafe {
            (calls.multiply)(
                *handle, TRANSPOSED, AS_IT_IS, size(makes)?, size(count)?, size(reads)?, &one,
                at(matrix.cu_deviceptr()), BF16, size(reads)?, at(rows.cu_deviceptr()), BF16, size(reads)?, &zero,
                at(to.cu_deviceptr()), BF16, size(makes)?, COMPUTE_IN_F32, TENSOR_UNITS,
            )
        };
        good(status, "a product").map_err(|error| Error::new(format!("{error}, of {count} rows, {reads} to {makes}")))
    }
}
